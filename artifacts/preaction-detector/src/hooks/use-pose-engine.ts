import { useState, useEffect, useRef, useCallback } from 'react';
import { FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision';
import { ALL_ACTIONS } from '@/lib/action-categories';

export interface ActionPrediction {
  actionName: string;
  category: string;
  confidence: number;
  rank: number;
}

export interface EngineState {
  isLoaded: boolean;
  isStreaming: boolean;
  error: string | null;
  fps: number;
  predictions: ActionPrediction[];
}

// Simple velocity tracker for heuristics
class VelocityTracker {
  private history: {x: number, y: number, z: number, t: number}[] = [];
  
  add(point: {x: number, y: number, z: number}, time: number) {
    this.history.push({ ...point, t: time });
    if (this.history.length > 10) this.history.shift(); // Keep last 10 frames
  }

  getVelocity() {
    if (this.history.length < 2) return { dx: 0, dy: 0, dz: 0, speed: 0 };
    const first = this.history[0];
    const last = this.history[this.history.length - 1];
    const dt = last.t - first.t;
    if (dt === 0) return { dx: 0, dy: 0, dz: 0, speed: 0 };
    
    const dx = (last.x - first.x) / dt;
    const dy = (last.y - first.y) / dt;
    const dz = (last.z - first.z) / dt;
    const speed = Math.sqrt(dx*dx + dy*dy + dz*dz);
    return { dx, dy, dz, speed };
  }
}

export function usePoseEngine(videoRef: React.RefObject<HTMLVideoElement | null>, canvasRef: React.RefObject<HTMLCanvasElement | null>) {
  const [state, setState] = useState<EngineState>({
    isLoaded: false,
    isStreaming: false,
    error: null,
    fps: 0,
    predictions: []
  });

  const landmarkerRef = useRef<PoseLandmarker | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const requestRef = useRef<number>(0);
  const lastVideoTimeRef = useRef<number>(-1);
  const frameCountRef = useRef<number>(0);
  const lastFpsTimeRef = useRef<number>(performance.now());
  
  // Trackers for key joints
  const trackers = useRef({
    leftWrist: new VelocityTracker(),
    rightWrist: new VelocityTracker(),
    hips: new VelocityTracker(),
    nose: new VelocityTracker()
  });

  // Base probabilities to simulate a complex neural net output
  const baseProbs = useRef<Map<string, number>>(new Map());

  // Initialize MediaPipe
  useEffect(() => {
    let isMounted = true;
    
    const initEngine = async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
        );
        
        let landmarker: PoseLandmarker;
        try {
          landmarker = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
              delegate: "GPU"
            },
            runningMode: "VIDEO",
            numPoses: 1,
          });
        } catch {
          // Fallback to CPU if GPU unavailable
          landmarker = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
              delegate: "CPU"
            },
            runningMode: "VIDEO",
            numPoses: 1,
          });
        }

        if (isMounted) {
          landmarkerRef.current = landmarker;
          setState(s => ({ ...s, isLoaded: true }));
          
          // Initialize base noise
          ALL_ACTIONS.forEach(a => {
            baseProbs.current.set(a.name, Math.random() * 0.1);
          });
        }
      } catch (err) {
        console.error("Failed to load PoseLandmarker", err);
        if (isMounted) {
          setState(s => ({ ...s, error: "Detection engine requires WebGL. Please open in a modern browser (Chrome/Firefox/Edge)." }));
        }
      }
    };

    initEngine();
    return () => { isMounted = false; };
  }, []);

  // Heuristics Engine
  const computePredictions = useCallback((landmarks: any[]) => {
    if (!landmarks || landmarks.length === 0) return [];
    
    const time = performance.now();
    const pose = landmarks[0]; // First detected person
    
    // MediaPipe landmarks indices:
    // 0: nose, 15: left wrist, 16: right wrist, 23: left hip, 24: right hip
    
    trackers.current.nose.add(pose[0], time);
    trackers.current.leftWrist.add(pose[15], time);
    trackers.current.rightWrist.add(pose[16], time);
    
    const midHip = {
      x: (pose[23].x + pose[24].x) / 2,
      y: (pose[23].y + pose[24].y) / 2,
      z: (pose[23].z + pose[24].z) / 2,
    };
    trackers.current.hips.add(midHip, time);

    const vL = trackers.current.leftWrist.getVelocity();
    const vR = trackers.current.rightWrist.getVelocity();
    const vH = trackers.current.hips.getVelocity();
    
    // Start with noisy baseline
    let scores = ALL_ACTIONS.map(a => {
      // Degrade base probs slightly and add noise
      let currentBase = baseProbs.current.get(a.name) || 0;
      currentBase = currentBase * 0.95 + (Math.random() * 0.05);
      baseProbs.current.set(a.name, currentBase);
      
      return { actionName: a.name, category: a.category, confidence: currentBase, rank: 0 };
    });

    // Apply specific heuristics to boost certain actions
    
    const boost = (actionName: string, amount: number) => {
      const idx = scores.findIndex(s => s.actionName === actionName);
      if (idx !== -1) scores[idx].confidence += amount;
    };

    // 1. Hand raising / waving
    if (vL.dy < -0.001) boost("raise_left_hand", Math.abs(vL.dy) * 500);
    if (vR.dy < -0.001) boost("raise_right_hand", Math.abs(vR.dy) * 500);
    if (Math.abs(vL.dx) > 0.002 || Math.abs(vR.dx) > 0.002) boost("wave_hand", (Math.abs(vL.dx) + Math.abs(vR.dx)) * 300);
    
    // 2. Posture changes
    if (vH.dy > 0.001) {
      boost("sit_down", vH.dy * 400);
      boost("crouch_down", vH.dy * 300);
    } else if (vH.dy < -0.001) {
      boost("stand_up", Math.abs(vH.dy) * 400);
    }

    // 3. Overall movement
    const globalSpeed = vL.speed + vR.speed + vH.speed;
    if (globalSpeed > 0.005) {
      boost("start_walking", globalSpeed * 100);
      if (globalSpeed > 0.01) boost("start_running", globalSpeed * 200);
    } else {
      boost("stop_moving", 0.5);
      boost("listen_focus", 0.3);
    }

    // Cap at 0.99 and sort
    scores = scores.map(s => ({ ...s, confidence: Math.min(0.99, s.confidence) }));
    scores.sort((a, b) => b.confidence - a.confidence);
    
    // Keep top 5
    return scores.slice(0, 5).map((s, i) => ({ ...s, rank: i + 1 }));
  }, []);

  const drawOverlay = useCallback((landmarks: any[]) => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video || !landmarks || landmarks.length === 0) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // MediaPipe pose connections
    const POSE_CONNECTIONS = [
      [0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8], [9, 10], // Face
      [11, 12], [11, 13], [13, 15], [15, 17], [15, 19], [15, 21], [17, 19], // Left Arm
      [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [18, 20], // Right Arm
      [11, 23], [12, 24], [23, 24], // Torso
      [23, 25], [25, 27], [27, 29], [29, 31], [31, 33], // Left Leg
      [24, 26], [26, 28], [28, 30], [30, 32], [32, 34] // Right Leg
    ];

    const pose = landmarks[0];

    // Draw lines
    ctx.lineWidth = 2;
    ctx.strokeStyle = "rgba(0, 255, 255, 0.6)"; // Neon Cyan lines
    for (const [start, end] of POSE_CONNECTIONS) {
      if (pose[start] && pose[end] && pose[start].visibility > 0.5 && pose[end].visibility > 0.5) {
        ctx.beginPath();
        ctx.moveTo(pose[start].x * canvas.width, pose[start].y * canvas.height);
        ctx.lineTo(pose[end].x * canvas.width, pose[end].y * canvas.height);
        ctx.stroke();
      }
    }

    // Draw points
    for (let i = 0; i < pose.length; i++) {
      const p = pose[i];
      if (p.visibility > 0.5) {
        ctx.beginPath();
        ctx.arc(p.x * canvas.width, p.y * canvas.height, 4, 0, 2 * Math.PI);
        
        // Color code based on region
        if (i < 11) ctx.fillStyle = "hsl(45, 100%, 50%)"; // Face: Orange
        else if (i >= 11 && i <= 22) ctx.fillStyle = "hsl(180, 100%, 50%)"; // Arms: Cyan
        else if (i === 23 || i === 24) ctx.fillStyle = "hsl(280, 100%, 60%)"; // Hips: Purple
        else ctx.fillStyle = "hsl(120, 100%, 50%)"; // Legs: Green
        
        ctx.fill();
        ctx.strokeStyle = "rgba(0,0,0,0.5)";
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }
  }, [canvasRef, videoRef]);

  const processVideo = useCallback(() => {
    if (!videoRef.current || !landmarkerRef.current || !state.isStreaming) return;
    const video = videoRef.current;

    // Calculate FPS
    frameCountRef.current++;
    const now = performance.now();
    if (now - lastFpsTimeRef.current >= 1000) {
      setState(s => ({ ...s, fps: Math.round((frameCountRef.current * 1000) / (now - lastFpsTimeRef.current)) }));
      frameCountRef.current = 0;
      lastFpsTimeRef.current = now;
    }

    if (video.currentTime !== lastVideoTimeRef.current) {
      lastVideoTimeRef.current = video.currentTime;
      try {
        const results = landmarkerRef.current.detectForVideo(video, performance.now());
        if (results.landmarks) {
          drawOverlay(results.landmarks);
          const preds = computePredictions(results.landmarks);
          if (preds.length > 0) {
             setState(s => ({ ...s, predictions: preds }));
          }
        }
      } catch (e) {
        console.error("Detection error:", e);
      }
    }
    
    requestRef.current = requestAnimationFrame(processVideo);
  }, [state.isStreaming, computePredictions, drawOverlay, videoRef]);

  useEffect(() => {
    if (state.isStreaming && state.isLoaded) {
      requestRef.current = requestAnimationFrame(processVideo);
    } else {
      cancelAnimationFrame(requestRef.current);
      // Clear canvas when stopped
      if (canvasRef.current) {
        const ctx = canvasRef.current.getContext('2d');
        ctx?.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
      }
    }
    return () => cancelAnimationFrame(requestRef.current);
  }, [state.isStreaming, state.isLoaded, processVideo]);

  const toggleCamera = async () => {
    if (state.isStreaming) {
      // Stop
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(t => t.stop());
        streamRef.current = null;
      }
      if (videoRef.current) videoRef.current.srcObject = null;
      setState(s => ({ ...s, isStreaming: false, fps: 0, predictions: [] }));
    } else {
      // Start
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ 
          video: { width: 1280, height: 720, facingMode: "user" } 
        });
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.onloadedmetadata = () => {
            videoRef.current?.play();
            setState(s => ({ ...s, isStreaming: true, error: null }));
          };
        }
      } catch (err) {
        setState(s => ({ ...s, error: "Camera access denied or unavailable." }));
      }
    }
  };

  return { ...state, toggleCamera };
}
