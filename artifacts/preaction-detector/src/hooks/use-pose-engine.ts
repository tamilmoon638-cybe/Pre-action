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
  loadingStatus: string;
}

// ─── MediaPipe landmark indices ───────────────────────────────────────────────
const LM = {
  NOSE: 0,
  L_EYE_INNER: 1, L_EYE: 2, L_EYE_OUTER: 3,
  R_EYE_INNER: 4, R_EYE: 5, R_EYE_OUTER: 6,
  L_EAR: 7, R_EAR: 8,
  MOUTH_L: 9, MOUTH_R: 10,
  L_SHOULDER: 11, R_SHOULDER: 12,
  L_ELBOW: 13, R_ELBOW: 14,
  L_WRIST: 15, R_WRIST: 16,
  L_PINKY: 17, R_PINKY: 18,
  L_INDEX: 19, R_INDEX: 20,
  L_THUMB: 21, R_THUMB: 22,
  L_HIP: 23, R_HIP: 24,
  L_KNEE: 25, R_KNEE: 26,
  L_ANKLE: 27, R_ANKLE: 28,
  L_HEEL: 29, R_HEEL: 30,
  L_FOOT: 31, R_FOOT: 32,
};

// ─── 3D point type ────────────────────────────────────────────────────────────
type Pt = { x: number; y: number; z: number; visibility?: number };

// ─── Vector math ──────────────────────────────────────────────────────────────
function sub(a: Pt, b: Pt): Pt { return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z }; }
function dot(a: Pt, b: Pt): number { return a.x * b.x + a.y * b.y + a.z * b.z; }
function mag(v: Pt): number { return Math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }
function angleDeg(a: Pt, pivot: Pt, b: Pt): number {
  const va = sub(a, pivot), vb = sub(b, pivot);
  const m = mag(va) * mag(vb);
  if (m === 0) return 180;
  return (Math.acos(Math.max(-1, Math.min(1, dot(va, vb) / m))) * 180) / Math.PI;
}
function midpoint(a: Pt, b: Pt): Pt { return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: (a.z + b.z) / 2 }; }

// ─── Clamp helper ─────────────────────────────────────────────────────────────
function clamp(v: number, lo = 0, hi = 1): number { return Math.max(lo, Math.min(hi, v)); }
function ramp(v: number, lo: number, hi: number): number { return clamp((v - lo) / (hi - lo)); }

// ─── Landmark history buffer ──────────────────────────────────────────────────
const HISTORY_LEN = 30; // 1 second at 30 fps

interface FrameFeatures {
  ts: number;
  pose: Pt[];
  // Normalized positions (relative to torso height, hip center as origin)
  norm: Pt[];
  torsoH: number;
  // Joint angles (degrees)
  lElbow: number; rElbow: number;
  lKnee: number;  rKnee: number;
  lHip: number;   rHip: number;
  lShoulder: number; rShoulder: number;
  // Key positions (normalized)
  hipCenter: Pt; shoulderCenter: Pt; headCenter: Pt;
  lWristNorm: Pt; rWristNorm: Pt;
  lAnkleNorm: Pt; rAnkleNorm: Pt;
  lKneeNorm: Pt;  rKneeNorm: Pt;
  // Relative heights (positive = above hip center)
  lWristY: number; rWristY: number;
  shoulderY: number; noseY: number;
  lAnkleY: number; rAnkleY: number;
  lKneeY: number;  rKneeY: number;
  // Horizontal positions (positive = right, normalized)
  lWristX: number; rWristX: number; noseX: number;
  // Depth (z) values
  lWristZ: number; rWristZ: number;
  // Stance width
  stanceW: number;
  // Head orientation
  headYaw: number;   // nose-to-ear horizontal offset, + = looking right
  headPitch: number; // nose-to-ear vertical offset
}

// ─── Softmax ──────────────────────────────────────────────────────────────────
function softmax(scores: number[], temperature = 0.15): number[] {
  const scaled = scores.map(s => s / temperature);
  const maxV = Math.max(...scaled);
  const exps = scaled.map(s => Math.exp(s - maxV));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(e => e / sum);
}

// ─── Main hook ────────────────────────────────────────────────────────────────
export function usePoseEngine(
  videoRef: React.RefObject<HTMLVideoElement | null>,
  canvasRef: React.RefObject<HTMLCanvasElement | null>
) {
  const [state, setState] = useState<EngineState>({
    isLoaded: false, isStreaming: false,
    error: null, fps: 0, predictions: [],
    loadingStatus: 'Initializing...'
  });

  const landmarkerRef = useRef<PoseLandmarker | null>(null);
  const streamRef    = useRef<MediaStream | null>(null);
  const requestRef   = useRef<number>(0);
  const lastTimeRef  = useRef<number>(-1);
  const frameCountRef = useRef<number>(0);
  const lastFpsRef   = useRef<number>(performance.now());
  const isStreamingRef = useRef(false);

  // Frame history + smoothed scores
  const historyRef  = useRef<FrameFeatures[]>([]);
  const smoothedRef = useRef<Map<string, number>>(new Map());

  // ── Initialise MediaPipe ────────────────────────────────────────────────────
  useEffect(() => {
    let mounted = true;
    const WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
    const MODEL    = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task';
    const MODEL_LITE = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

    const tryCreate = async (vision: unknown, modelPath: string, delegate: 'GPU' | 'CPU') => {
      return PoseLandmarker.createFromOptions(vision as Parameters<typeof PoseLandmarker.createFromOptions>[0], {
        baseOptions: { modelAssetPath: modelPath, delegate },
        runningMode: 'VIDEO',
        numPoses: 1,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
    };

    (async () => {
      try {
        if (mounted) setState(s => ({ ...s, loadingStatus: 'Loading WASM runtime…' }));
        const vision = await FilesetResolver.forVisionTasks(WASM_CDN);

        // Try GPU full model → GPU lite → CPU full → CPU lite
        const attempts: Array<[string, 'GPU' | 'CPU']> = [
          [MODEL, 'GPU'], [MODEL_LITE, 'GPU'],
          [MODEL, 'CPU'], [MODEL_LITE, 'CPU'],
        ];

        let landmarker: PoseLandmarker | null = null;
        for (const [model, delegate] of attempts) {
          try {
            if (mounted) setState(s => ({ ...s, loadingStatus: `Loading model (${delegate})…` }));
            landmarker = await tryCreate(vision, model, delegate);
            break;
          } catch { /* try next */ }
        }

        if (!landmarker) throw new Error('All model load attempts failed');

        if (mounted) {
          landmarkerRef.current = landmarker;
          ALL_ACTIONS.forEach(a => smoothedRef.current.set(a.name, 0));
          setState(s => ({ ...s, isLoaded: true, loadingStatus: 'Engine ready' }));
        }
      } catch (err) {
        console.error('PoseLandmarker init failed', err);
        if (mounted) setState(s => ({ ...s, error: 'Detection engine failed to load. Use Chrome/Firefox with WebGL enabled.' }));
      }
    })();

    return () => { mounted = false; };
  }, []);

  // ── Feature extraction ──────────────────────────────────────────────────────
  const extractFeatures = useCallback((pose: Pt[]): FrameFeatures | null => {
    if (!pose || pose.length < 33) return null;

    const lS = pose[LM.L_SHOULDER], rS = pose[LM.R_SHOULDER];
    const lH = pose[LM.L_HIP],     rH = pose[LM.R_HIP];
    const hipC = midpoint(lH, rH);
    const shouC = midpoint(lS, rS);
    const torsoH = Math.max(0.01, mag(sub(shouC, hipC)));

    // Normalise: translate so hipCenter = (0,0,0), scale by torsoH
    const norm = (pt: Pt): Pt => ({
      x: (pt.x - hipC.x) / torsoH,
      y: (hipC.y - pt.y) / torsoH,  // flip y so up is positive
      z: (pt.z - hipC.z) / torsoH,
    });

    const normPts = pose.map(norm);
    const nLW = normPts[LM.L_WRIST], nRW = normPts[LM.R_WRIST];
    const nLA = normPts[LM.L_ANKLE], nRA = normPts[LM.R_ANKLE];
    const nLK = normPts[LM.L_KNEE],  nRK = normPts[LM.R_KNEE];
    const nNose = normPts[LM.NOSE];
    const nShouC = norm(shouC);

    // Ears for head orientation
    const lEar = normPts[LM.L_EAR], rEar = normPts[LM.R_EAR];
    const earMid = { x: (lEar.x + rEar.x) / 2, y: (lEar.y + rEar.y) / 2, z: lEar.z };
    const headYaw   = (nNose.x - earMid.x) * 10;   // + = looking right
    const headPitch = (nNose.y - earMid.y) * 10;   // + = looking up

    const stanceW = Math.abs((pose[LM.L_ANKLE].x - pose[LM.R_ANKLE].x)) / torsoH;

    return {
      ts: performance.now(),
      pose, norm: normPts, torsoH,
      lElbow: angleDeg(pose[LM.L_SHOULDER], pose[LM.L_ELBOW], pose[LM.L_WRIST]),
      rElbow: angleDeg(pose[LM.R_SHOULDER], pose[LM.R_ELBOW], pose[LM.R_WRIST]),
      lKnee:  angleDeg(pose[LM.L_HIP],     pose[LM.L_KNEE],  pose[LM.L_ANKLE]),
      rKnee:  angleDeg(pose[LM.R_HIP],     pose[LM.R_KNEE],  pose[LM.R_ANKLE]),
      lHip:   angleDeg(pose[LM.L_SHOULDER],pose[LM.L_HIP],   pose[LM.L_KNEE]),
      rHip:   angleDeg(pose[LM.R_SHOULDER],pose[LM.R_HIP],   pose[LM.R_KNEE]),
      lShoulder: angleDeg(pose[LM.L_ELBOW],pose[LM.L_SHOULDER],pose[LM.L_HIP]),
      rShoulder: angleDeg(pose[LM.R_ELBOW],pose[LM.R_SHOULDER],pose[LM.R_HIP]),
      hipCenter: norm(hipC), shoulderCenter: nShouC, headCenter: nNose,
      lWristNorm: nLW, rWristNorm: nRW,
      lAnkleNorm: nLA, rAnkleNorm: nRA,
      lKneeNorm: nLK, rKneeNorm: nRK,
      lWristY: nLW.y, rWristY: nRW.y,
      shoulderY: nShouC.y, noseY: nNose.y,
      lAnkleY: nLA.y, rAnkleY: nRA.y,
      lKneeY: nLK.y, rKneeY: nRK.y,
      lWristX: nLW.x, rWristX: nRW.x, noseX: nNose.x,
      lWristZ: nLW.z, rWristZ: nRW.z,
      stanceW, headYaw, headPitch,
    };
  }, []);

  // ── Velocity helper over history ────────────────────────────────────────────
  const vel = (getY: (f: FrameFeatures) => number, frames = 8): number => {
    const h = historyRef.current;
    if (h.length < 2) return 0;
    const n = Math.min(frames, h.length);
    const newest = h[h.length - 1], oldest = h[h.length - n];
    const dt = (newest.ts - oldest.ts) / 1000;
    if (dt < 0.001) return 0;
    return (getY(newest) - getY(oldest)) / dt;
  };

  const velPt = (get: (f: FrameFeatures) => Pt, frames = 8) => {
    const h = historyRef.current;
    if (h.length < 2) return { x: 0, y: 0, z: 0, speed: 0 };
    const n = Math.min(frames, h.length);
    const newest = h[h.length - 1], oldest = h[h.length - n];
    const dt = (newest.ts - oldest.ts) / 1000;
    if (dt < 0.001) return { x: 0, y: 0, z: 0, speed: 0 };
    const a = get(newest), b = get(oldest);
    const dx = (a.x - b.x) / dt, dy = (a.y - b.y) / dt, dz = (a.z - b.z) / dt;
    return { x: dx, y: dy, z: dz, speed: Math.sqrt(dx * dx + dy * dy + dz * dz) };
  };

  const oscillation = (getV: (f: FrameFeatures) => number, frames = 20): number => {
    const h = historyRef.current;
    if (h.length < 4) return 0;
    const slice = h.slice(-frames).map(getV);
    let sign = Math.sign(slice[1] - slice[0]);
    let crossings = 0;
    for (let i = 1; i < slice.length - 1; i++) {
      const newSign = Math.sign(slice[i + 1] - slice[i]);
      if (newSign !== 0 && newSign !== sign) { crossings++; sign = newSign; }
    }
    return crossings / frames;
  };

  // ── Score all 118 actions ──────────────────────────────────────────────────
  const computeRawScores = useCallback((): Map<string, number> => {
    const scores = new Map<string, number>();
    ALL_ACTIONS.forEach(a => scores.set(a.name, 0));

    const h = historyRef.current;
    if (h.length < 2) return scores;

    const f = h[h.length - 1]; // current frame

    // ── Velocities ─────────────────────────────────────────────────────────
    const vLW  = velPt(f => f.lWristNorm);
    const vRW  = velPt(f => f.rWristNorm);
    const vHip = velPt(f => f.hipCenter);
    const vNose= velPt(f => f.headCenter);
    const vLA  = velPt(f => f.lAnkleNorm);
    const vRA  = velPt(f => f.rAnkleNorm);
    const vLK  = velPt(f => f.lKneeNorm);
    const vRK  = velPt(f => f.rKneeNorm);
    const vLS  = velPt(f => f.norm[LM.L_SHOULDER]);
    const vRS  = velPt(f => f.norm[LM.R_SHOULDER]);

    const globalBodySpeed = (vHip.speed + vNose.speed) / 2;
    const armSpeed = (vLW.speed + vRW.speed) / 2;
    const legSpeed = (vLA.speed + vRA.speed) / 2;

    // ── Current frame derived values ────────────────────────────────────────
    const lWristAboveShoul  = f.lWristY - f.shoulderY;  // + = wrist above shoulder
    const rWristAboveShoul  = f.rWristY - f.shoulderY;
    const lWristAboveHip    = f.lWristY;
    const rWristAboveHip    = f.rWristY;
    const hipHeightAbsY     = f.hipCenter.y;             // in normalised coords
    const kneeAvgAngle      = (f.lKnee + f.rKnee) / 2;
    const elbowAvgAngle     = (f.lElbow + f.rElbow) / 2;
    const spineForward      = (f.norm[LM.L_SHOULDER].z + f.norm[LM.R_SHOULDER].z) / 2;

    const wristDist = mag(sub(f.lWristNorm, f.rWristNorm));
    const wristMidX = (f.lWristX + f.rWristX) / 2;
    const wristMidY = (f.lWristY + f.rWristY) / 2;

    // History-based
    const hipVelY  = vel(fr => fr.hipCenter.y);           // + = moving up
    const noseVelX = vel(fr => fr.noseX, 6);
    const noseVelY = vel(fr => fr.noseY, 6);
    const lWristVelY = vel(fr => fr.lWristY);
    const rWristVelY = vel(fr => fr.rWristY);
    const lWristVelX = vel(fr => fr.lWristX);
    const rWristVelX = vel(fr => fr.rWristX);
    const lAnkleVelY = vel(fr => fr.lAnkleY, 6);
    const rAnkleVelY = vel(fr => fr.rAnkleY, 6);
    const lKneeVelY  = vel(fr => fr.lKneeY, 6);
    const rKneeVelY  = vel(fr => fr.rKneeY, 6);

    // Wrist oscillation (waving)
    const lWristOsc = oscillation(fr => fr.lWristX);
    const rWristOsc = oscillation(fr => fr.rWristX);
    const headYawOsc = oscillation(fr => fr.headYaw);
    const headPitchOsc = oscillation(fr => fr.headPitch);

    const s = (name: string, v: number) => {
      scores.set(name, (scores.get(name) ?? 0) + clamp(v));
    };

    // ════════════════════════════════════════════════════════════════════════
    // CATEGORY 1 — Locomotion & Movement
    // ════════════════════════════════════════════════════════════════════════
    // start_walking: moderate body speed, alternating knee/hip motion, upright
    s('start_walking', ramp(globalBodySpeed, 0.3, 1.2) * 0.7
      + ramp(legSpeed, 0.2, 0.8) * 0.3);
    // start_running: high body speed
    s('start_running', ramp(globalBodySpeed, 1.2, 3.0) * 0.8
      + ramp(legSpeed, 0.8, 2.0) * 0.2);
    // start_jogging: between walking and running speed
    s('start_jogging', ramp(globalBodySpeed, 0.7, 1.5) * 0.7
      + ramp(legSpeed, 0.4, 1.2) * 0.3);
    // stop_moving: was moving, now nearly still
    const prevSpeed = h.length > 10 
      ? velPt(fr => fr.hipCenter, Math.min(10, h.length - 1)).speed : 0;
    s('stop_moving', ramp(prevSpeed, 0.2, 0.8) * ramp(0.5 - globalBodySpeed, 0, 0.4) * 0.8);
    // turn_left: nose moving left, shoulder rotation
    s('turn_left',  ramp(-noseVelX, 0.2, 1.0) * 0.7 + ramp(f.headYaw, -2, -0.5) * 0.3);
    s('turn_right', ramp( noseVelX, 0.2, 1.0) * 0.7 + ramp(f.headYaw, 0.5, 2) * 0.3);
    // turn_around: very large horizontal head movement
    s('turn_around', ramp(Math.abs(noseVelX), 1.5, 3.5) * 0.8);
    // change_direction: sudden speed change in x
    const vHipX = vel(fr => fr.hipCenter.x, 4);
    s('change_direction', ramp(Math.abs(vHipX), 0.5, 2.0) * 0.7);
    // step_forward: z velocity (toward camera)
    s('step_forward',  ramp(-vHip.z, 0.3, 1.5) * 0.8);
    s('step_backward', ramp( vHip.z, 0.3, 1.5) * 0.8);
    // sidestep: lateral body movement
    const vHipX2 = vel(fr => fr.hipCenter.x, 8);
    s('sidestep', ramp(Math.abs(vHipX2), 0.4, 1.5) * ramp(0.3 - globalBodySpeed * 0.1, 0, 0.2) * 0.7);
    // climb_stairs: legs lifting alternately and body moving up
    s('climb_stairs', ramp(Math.max(lKneeVelY, rKneeVelY), 0.4, 1.5) * 0.5
      + ramp(hipVelY, 0.1, 0.8) * 0.5);
    // descend_stairs: body moving down with knee flexion
    s('descend_stairs', ramp(-hipVelY, 0.1, 0.8) * 0.5
      + ramp(180 - kneeAvgAngle, 20, 60) * 0.5);
    // start_crawling: hip very low, arms and legs all active
    s('start_crawling', ramp(1.5 - f.hipCenter.y, 0, 0.8) * 0.5
      + ramp(armSpeed, 0.3, 1.0) * 0.3 + ramp(legSpeed, 0.3, 1.0) * 0.2);
    // start_sprinting: very high speed
    s('start_sprinting', ramp(globalBodySpeed, 2.0, 4.0) * 0.8
      + ramp(legSpeed, 1.5, 3.0) * 0.2);

    // ════════════════════════════════════════════════════════════════════════
    // CATEGORY 2 — Posture Changes
    // ════════════════════════════════════════════════════════════════════════
    // stand_up: hips moving up fast
    s('stand_up', ramp(hipVelY, 0.5, 2.5) * 0.8
      + ramp(kneeAvgAngle, 130, 170) * 0.2);
    // sit_down: hips moving down
    s('sit_down', ramp(-hipVelY, 0.5, 2.0) * 0.8
      + ramp(180 - kneeAvgAngle, 30, 100) * 0.2);
    // lie_down: hips dropping fast, large change in body orientation
    s('lie_down', ramp(-hipVelY, 1.0, 3.0) * 0.7
      + ramp(1.5 - f.hipCenter.y, 0.5, 1.2) * 0.3);
    // get_up_from_lying: hips rising from very low
    s('get_up_from_lying', ramp(hipVelY, 0.5, 3.0) * 0.7
      + ramp(1.5 - f.hipCenter.y, 0, 0.5) * 0.3);
    // crouch_down: hips going down, knees bending
    s('crouch_down', ramp(-hipVelY, 0.3, 1.5) * 0.6
      + ramp(180 - kneeAvgAngle, 40, 80) * 0.4);
    // kneel_down: hips very low, one knee at ground level
    s('kneel_down', ramp(1.5 - f.hipCenter.y, 0.3, 1.0) * 0.6
      + ramp(-hipVelY, 0.2, 1.0) * 0.4);
    // rise_from_kneeling: hips going up from low position
    s('rise_from_kneeling', ramp(hipVelY, 0.5, 2.0) * 0.7
      + ramp(1.5 - f.hipCenter.y, 0, 0.4) * 0.3);
    // bend_forward: shoulders moving forward/down relative to hips, spine angle
    s('bend_forward', ramp(spineForward, 0.2, 0.8) * 0.7
      + ramp(vel(fr => fr.shoulderCenter.y, 6), -2.0, -0.5) * 0.3);
    // lean_back: spine negative z
    s('lean_back', ramp(-spineForward, 0.1, 0.5) * 0.8);
    // lean_sideways: one shoulder higher than other
    const shoulderDiffY = Math.abs(f.norm[LM.L_SHOULDER].y - f.norm[LM.R_SHOULDER].y);
    s('lean_sideways', ramp(shoulderDiffY, 0.1, 0.4) * 0.8);
    // arch_back: shoulders pulled back (z negative) and hips forward
    s('arch_back', ramp(-spineForward, 0.2, 0.6) * 0.6
      + ramp(ramp(elbowAvgAngle, 100, 170), 0.5, 1.0) * 0.4);
    // slouch: shoulders rounded forward, head drooping
    s('slouch', ramp(spineForward, 0.15, 0.5) * 0.5
      + ramp(1.8 - f.noseY, 0, 0.5) * 0.5);

    // ════════════════════════════════════════════════════════════════════════
    // CATEGORY 3 — Upper Body Actions
    // ════════════════════════════════════════════════════════════════════════
    // raise_left_hand: left wrist moving upward above shoulder
    s('raise_left_hand', ramp(lWristAboveShoul + 0.2, 0, 0.8) * 0.6
      + ramp(lWristVelY, 0.3, 1.5) * 0.4);
    s('raise_right_hand', ramp(rWristAboveShoul + 0.2, 0, 0.8) * 0.6
      + ramp(rWristVelY, 0.3, 1.5) * 0.4);
    // lower_hand: wrist moving downward from above shoulder
    s('lower_hand', ramp(-Math.min(lWristVelY, rWristVelY), 0.5, 2.0) * 0.7
      + ramp(Math.max(lWristAboveShoul, rWristAboveShoul), 0.1, 0.6) * 0.3);
    // wave_hand: horizontal oscillation of raised hand
    s('wave_hand', (lWristOsc + rWristOsc) * 0.5
      + ramp(Math.max(lWristAboveShoul, rWristAboveShoul), 0, 0.5) * 0.3);
    // point_at_object: one arm extended fully (elbow near 180), wrist above hip
    const armExtended = ramp(Math.max(180 - f.lElbow, 180 - f.rElbow), 10, 40);
    s('point_at_object', armExtended * 0.7
      + ramp(Math.max(lWristAboveHip, rWristAboveHip), 0.3, 1.0) * 0.3);
    // clap_hands: both wrists near each other, horizontal motion toward each other
    s('clap_hands', ramp(1.5 - wristDist, 0.7, 1.4) * 0.6
      + ramp(Math.abs(lWristVelX + rWristVelX) * 0.5, 0.2, 1.0) * 0.4); // converging
    // cross_arms: wrists on opposite sides of body
    const armsX_crossed = f.lWristX < 0 && f.rWristX > 0 ? 0 :
                          f.lWristX > 0.2 && f.rWristX < -0.2 ? 1 : 0;
    s('cross_arms', armsX_crossed * 0.8);
    s('uncross_arms', (1 - armsX_crossed) * ramp(armSpeed, 0.2, 0.8) * 0.6);
    // fold_arms: wrists near elbows, crossing
    s('fold_arms', ramp(1.2 - wristDist, 0.5, 1.0) * 0.6
      + ramp(ramp(elbowAvgAngle, 60, 100), 0.5, 1.0) * 0.4);
    // stretch_arms: both wrists far apart, elbows extended
    s('stretch_arms', ramp(wristDist, 1.5, 2.5) * 0.6
      + ramp(elbowAvgAngle, 150, 180) * 0.4);
    // reach_forward: wrists moving toward camera (z decreasing = closer)
    s('reach_forward', ramp(-(vLW.z + vRW.z) / 2, 0.5, 2.0) * 0.8);
    s('reach_upward', ramp((lWristVelY + rWristVelY) / 2, 0.5, 2.0) * 0.7
      + ramp((lWristAboveShoul + rWristAboveShoul) / 2, 0.3, 0.8) * 0.3);
    s('reach_sideways', ramp(Math.max(Math.abs(f.lWristX), Math.abs(f.rWristX)), 1.2, 2.0) * 0.8);
    // grab_object: one hand extended, then closing (speed burst)
    s('grab_object', armExtended * 0.5 + ramp(armSpeed, 0.5, 1.5) * 0.5);
    s('release_object', ramp(armSpeed, 0.3, 1.0) * 0.5 + armExtended * 0.5);
    // throw_object: fast arm swing, wrist accelerating forward
    const throwScore = ramp((vLW.z + vRW.z) / 2, 1.0, 3.0) * 0.7 + ramp(armSpeed, 0.8, 2.0) * 0.3;
    s('throw_object', throwScore);
    s('throw_ball', throwScore * 0.9);
    // catch_object: hands positioned in front, arms extended toward camera
    s('catch_object', ramp(-(f.lWristZ + f.rWristZ) / 2, 0.2, 0.6) * 0.6
      + ramp(armSpeed, 0.2, 0.8) * 0.4);
    s('catch_ball', ramp(-(f.lWristZ + f.rWristZ) / 2, 0.2, 0.6) * 0.6
      + ramp(armSpeed, 0.2, 0.8) * 0.4);
    // push_object: both wrists moving forward (z), arms at mid-height
    s('push_object', ramp((vLW.z + vRW.z) / 2, 0.5, 2.0) * 0.7
      + ramp(wristMidY, 0, 0.5) * 0.3);
    // pull_object: both wrists moving back (z positive)
    s('pull_object', ramp(-(vLW.z + vRW.z) / 2, 0.5, 2.0) * 0.7);
    // lift_object: wrists moving up from below hip
    s('lift_object', ramp((lWristVelY + rWristVelY) / 2, 0.5, 2.0) * 0.7
      + ramp(-wristMidY, 0.1, 0.6) * 0.3);

    // ════════════════════════════════════════════════════════════════════════
    // CATEGORY 4 — Hand & Finger Actions
    // ════════════════════════════════════════════════════════════════════════
    // touch_face: wrist near nose/mouth landmarks
    const lWristToFace = mag(sub(f.lWristNorm, f.headCenter));
    const rWristToFace = mag(sub(f.rWristNorm, f.headCenter));
    s('touch_face', ramp(1.2 - Math.min(lWristToFace, rWristToFace), 0, 0.8) * 0.8);
    s('cover_mouth', ramp(1.2 - Math.min(lWristToFace, rWristToFace), 0, 0.8) * 0.6
      + ramp(0.5 - Math.abs(wristMidX), 0, 0.3) * 0.4);
    s('touch_head_hair', ramp(Math.max(lWristAboveShoul, rWristAboveShoul), 0.2, 0.8) * 0.5
      + ramp(1.2 - Math.min(lWristToFace, rWristToFace), 0, 0.5) * 0.5);
    // interlock_fingers: both wrists very close together at body center
    s('interlock_fingers', ramp(1.2 - wristDist, 0.9, 1.2) * 0.7
      + ramp(wristMidY, -0.2, 0.4) * 0.3);
    s('rub_hands', ramp(1.2 - wristDist, 0.9, 1.2) * 0.5
      + ramp(armSpeed, 0.3, 0.8) * 0.5);
    // thumbs_up_down: one hand raised, elbow bent (crude proxy)
    s('thumbs_up_down', ramp(Math.max(lWristAboveShoul, rWristAboveShoul), 0, 0.4) * 0.6
      + ramp(Math.min(f.lElbow, f.rElbow), 80, 130) * 0.4);
    s('make_fist', ramp(armSpeed, 0.1, 0.4) * 0.4);  // hard to detect without hand landmarks
    s('open_hand', ramp(armSpeed, 0.05, 0.2) * 0.3);
    s('point_index_finger', armExtended * 0.7);
    s('pinch_gesture', ramp(armSpeed, 0.05, 0.2) * 0.3);
    s('snap_fingers', ramp(armSpeed, 0.5, 1.0) * 0.5);
    // scratch: small repetitive arm movement near face/body
    s('scratch', (lWristOsc + rWristOsc) * 0.4
      + ramp(1.5 - lWristToFace - rWristToFace, 0, 0.8) * 0.4);
    // adjust_glasses: one wrist near face level, minimal movement
    s('adjust_glasses', ramp(1.0 - Math.min(lWristToFace, rWristToFace), 0, 0.4) * 0.7
      + ramp(0.15 - armSpeed, 0, 0.1) * 0.3);
    // hold_phone: one hand at face/ear level, still
    s('hold_phone', ramp(Math.max(lWristAboveShoul, rWristAboveShoul), -0.2, 0.3) * 0.5
      + ramp(0.1 - armSpeed, 0, 0.08) * 0.5);
    // type_swipe: hands at mid-level, small repetitive horizontal motion
    s('type_swipe', (lWristOsc + rWristOsc) * 0.4
      + ramp(wristMidY, -0.3, 0.4) * 0.4
      + ramp(0.2 - armSpeed, 0, 0.15) * 0.2);

    // ════════════════════════════════════════════════════════════════════════
    // CATEGORY 5 — Lower Body Actions
    // ════════════════════════════════════════════════════════════════════════
    // kick: one ankle rapidly forward/up with bent knee
    const lKickScore = ramp(Math.abs(vLA.y) + Math.abs(vLA.z), 1.0, 3.0);
    const rKickScore = ramp(Math.abs(vRA.y) + Math.abs(vRA.z), 1.0, 3.0);
    s('kick', Math.max(lKickScore, rKickScore) * 0.8);
    s('kick_ball', Math.max(lKickScore, rKickScore) * 0.7 + ramp(legSpeed, 0.8, 2.0) * 0.3);
    // stamp_foot: sudden downward ankle velocity
    s('stamp_foot', ramp(Math.max(-lAnkleVelY, -rAnkleVelY), 1.0, 3.0) * 0.8);
    // tap_foot: small repetitive downward ankle movement
    s('tap_foot', oscillation(fr => fr.lAnkleY + fr.rAnkleY, 20) * 0.8);
    // shift_weight: lateral hip movement
    s('shift_weight', ramp(Math.abs(vel(fr => fr.hipCenter.x, 10)), 0.2, 0.8) * 0.8);
    // lift_knee: one knee rising significantly
    s('lift_knee', ramp(Math.max(lKneeVelY, rKneeVelY), 0.5, 2.0) * 0.7
      + ramp(Math.max(f.lKneeY, f.rKneeY), 0.5, 1.2) * 0.3);
    // extend_leg: knee angle increasing (leg straightening)
    const kneeExtending = vel(fr => fr.lKnee + fr.rKnee, 6);
    s('extend_leg', ramp(kneeExtending, 20, 80) * 0.8);
    // cross_legs / uncross_legs: ankles crossing x-axis
    const ankleXDiff = f.lAnkleNorm.x - f.rAnkleNorm.x;
    s('cross_legs', ramp(ankleXDiff, 0.1, 0.5) * 0.8);
    s('uncross_legs', ramp(-ankleXDiff, 0.05, 0.3) * ramp(legSpeed, 0.1, 0.5) * 0.7);
    // squat: hips descending, knees bending significantly
    s('squat', ramp(-hipVelY, 0.3, 1.2) * 0.5
      + ramp(180 - kneeAvgAngle, 50, 100) * 0.3
      + ramp(f.stanceW, 0.8, 1.4) * 0.2);
    // lunge: one leg extended forward, knees bent asymmetrically
    const kneeDiff = Math.abs(f.lKnee - f.rKnee);
    s('lunge', ramp(kneeDiff, 30, 70) * 0.6 + ramp(f.stanceW, 1.0, 1.8) * 0.4);

    // ════════════════════════════════════════════════════════════════════════
    // CATEGORY 6 — Head & Facial Actions
    // ════════════════════════════════════════════════════════════════════════
    s('turn_head_left',  ramp(-f.headYaw, 0.5, 2.5) * 0.7 + ramp(-noseVelX, 0.3, 1.5) * 0.3);
    s('turn_head_right', ramp( f.headYaw, 0.5, 2.5) * 0.7 + ramp( noseVelX, 0.3, 1.5) * 0.3);
    s('look_up',   ramp( f.headPitch, 0.5, 2.0) * 0.7 + ramp( noseVelY, 0.2, 1.0) * 0.3);
    s('look_down', ramp(-f.headPitch, 0.5, 2.0) * 0.7 + ramp(-noseVelY, 0.2, 1.0) * 0.3);
    s('nod_head',  headPitchOsc * 0.9);
    s('shake_head', headYawOsc * 0.9);
    s('tilt_head', ramp(shoulderDiffY, 0.08, 0.25) * 0.7);
    s('look_at_person',  ramp(Math.abs(f.headYaw), 0.3, 1.5) * 0.5);
    s('look_at_object', ramp(Math.abs(f.headPitch), 0.3, 1.5) * 0.5);
    s('blink_rapidly', 0.05); // cannot detect blinks from pose landmarks alone
    s('raise_eyebrows', 0.05); // same
    s('open_mouth', 0.05);

    // ════════════════════════════════════════════════════════════════════════
    // CATEGORY 7 — Social & Interaction Actions
    // ════════════════════════════════════════════════════════════════════════
    // initiate_handshake: one arm extended forward at waist-shoulder height
    const handshakeArm = ramp(Math.max(f.rWristZ, f.lWristZ) * -1, 0.3, 0.8) * 
                         ramp(Math.max(rWristAboveHip, lWristAboveHip), 0.2, 0.8);
    s('initiate_handshake', handshakeArm * 0.8);
    // hug: both arms wide open then wrapping
    s('hug', ramp(wristDist, 1.5, 2.2) * 0.5 + ramp(armSpeed, 0.3, 1.0) * 0.5);
    // high_five: one hand raised high, extended forward
    s('high_five', ramp(Math.max(lWristAboveShoul, rWristAboveShoul), 0.4, 1.2) * 0.6
      + armExtended * 0.4);
    // wave_goodbye: wrist above shoulder with oscillation
    s('wave_goodbye', (lWristOsc + rWristOsc) * 0.5
      + ramp(Math.max(lWristAboveShoul, rWristAboveShoul), 0.3, 0.8) * 0.5);
    // approach_person: body moving forward (z toward camera)
    s('approach_person', ramp(-vHip.z, 0.3, 1.5) * 0.8);
    s('back_away', ramp(vHip.z, 0.3, 1.5) * 0.8);
    // start_talking / listen_focus: head orientation and movement
    s('start_talking', ramp(headPitchOsc + headYawOsc, 0.1, 0.4) * 0.5
      + ramp(0.2 - globalBodySpeed, 0, 0.15) * 0.5);
    s('listen_focus', ramp(0.1 - globalBodySpeed, 0, 0.08) * 0.6
      + ramp(Math.abs(f.headYaw), 0, 0.5) * 0.4);
    s('avoid_collision', ramp(Math.abs(vHip.x) + Math.abs(vHip.z), 0.5, 2.0) * 0.7);
    s('follow_person', ramp(globalBodySpeed, 0.2, 0.8) * 0.7);

    // ════════════════════════════════════════════════════════════════════════
    // CATEGORY 8 — Sports & Exercise Actions
    // ════════════════════════════════════════════════════════════════════════
    // jump: hips and all limbs accelerating upward
    const jumpScore = ramp(hipVelY, 1.0, 4.0) * 0.6
      + ramp((lAnkleVelY + rAnkleVelY) / 2, 0.5, 2.0) * 0.4;
    s('jump', jumpScore);
    s('hop', jumpScore * 0.8 + ramp(0.8 - f.stanceW, 0, 0.4) * 0.2);
    // skip: alternating leg lifts with body moving forward
    s('skip', ramp(Math.abs(lKneeVelY - rKneeVelY), 0.5, 1.5) * 0.6
      + ramp(globalBodySpeed, 0.3, 1.0) * 0.4);
    // swing_arm: large, fast lateral arm motion
    s('swing_arm', ramp(Math.max(Math.abs(vLW.x), Math.abs(vRW.x)), 0.8, 2.5) * 0.8);
    // prepare_to_hit: wide stance + both hands raised/back
    s('prepare_to_hit', ramp(f.stanceW, 0.8, 1.5) * 0.4
      + ramp(Math.max(lWristAboveHip, rWristAboveHip), 0.3, 0.8) * 0.6);

    // ════════════════════════════════════════════════════════════════════════
    // CATEGORY 9 — Daily Activities
    // ════════════════════════════════════════════════════════════════════════
    s('open_door',  armExtended * 0.6 + ramp(vRW.speed, 0.3, 1.0) * 0.4);
    s('close_door', armExtended * 0.5 + ramp(vRW.speed, 0.3, 1.0) * 0.5);
    // pick_up_item: wrists moving down then up, body bending forward
    s('pick_up_item', ramp(-Math.min(lWristVelY, rWristVelY), 0.5, 2.0) * 0.5
      + ramp(spineForward, 0.2, 0.6) * 0.5);
    s('put_down_item', ramp(-Math.min(lWristVelY, rWristVelY), 0.3, 1.5) * 0.6
      + ramp(wristMidY, -0.5, 0.2) * 0.4);
    s('open_drawer',  armExtended * 0.5 + ramp(-(vLW.z + vRW.z) / 2, 0.3, 1.2) * 0.5);
    s('close_drawer', armExtended * 0.5 + ramp((vLW.z + vRW.z) / 2, 0.3, 1.2) * 0.5);
    s('sit_on_chair', ramp(-hipVelY, 0.5, 1.5) * 0.7 + ramp(180 - kneeAvgAngle, 30, 90) * 0.3);
    s('get_off_chair', ramp(hipVelY, 0.5, 1.5) * 0.7);
    // drink_from_cup: one wrist rising toward mouth
    s('drink_from_cup', ramp(lWristAboveShoul + rWristAboveShoul, 0, 0.5) * 0.4
      + ramp(1.2 - Math.min(lWristToFace, rWristToFace), 0, 0.6) * 0.6);
    s('eat_food', ramp(1.2 - Math.min(lWristToFace, rWristToFace), 0, 0.6) * 0.7
      + ramp(wristMidY, 0.3, 0.8) * 0.3);

    // ════════════════════════════════════════════════════════════════════════
    // CATEGORY 10 — Emergency & Safety Actions
    // ════════════════════════════════════════════════════════════════════════
    // fall_detection: sudden large drop in hip height + high speed
    s('fall_detection', ramp(-hipVelY, 2.0, 6.0) * 0.7 + ramp(globalBodySpeed, 1.0, 3.0) * 0.3);
    // brace_for_impact: arms raised defensively, body crouching
    s('brace_for_impact', ramp(-hipVelY, 0.5, 2.0) * 0.4
      + ramp(Math.max(lWristAboveHip, rWristAboveHip), 0.5, 1.0) * 0.6);
    // duck_cover: head and hips dropping fast
    s('duck_cover', ramp(-hipVelY, 1.0, 3.0) * 0.6 + ramp(noseVelY, -3.0, -1.0) * 0.4);
    // run_away: very high speed movement
    s('run_away', ramp(globalBodySpeed, 2.0, 4.5) * 0.8 + ramp(legSpeed, 1.0, 2.5) * 0.2);
    // shield_face: hands raised to face level
    s('shield_face', ramp(Math.max(lWristAboveShoul, rWristAboveShoul), 0.2, 0.8) * 0.5
      + ramp(1.2 - Math.min(lWristToFace, rWristToFace), 0, 0.6) * 0.5);
    // reach_for_support: one arm extended sideways/forward at mid-height
    s('reach_for_support', armExtended * 0.6
      + ramp(Math.max(f.rWristX, -f.lWristX), 0.8, 1.5) * 0.4);

    return scores;
  }, []);

  // ── Draw skeleton overlay ──────────────────────────────────────────────────
  const drawOverlay = useCallback((landmarks: Pt[][]) => {
    const canvas = canvasRef.current, video = videoRef.current;
    if (!canvas || !video || !landmarks?.length) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    if (canvas.width !== video.videoWidth)  canvas.width  = video.videoWidth;
    if (canvas.height !== video.videoHeight) canvas.height = video.videoHeight;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const W = canvas.width, H = canvas.height;

    const CONNECTIONS: [number, number][] = [
      [LM.NOSE, LM.L_EYE_INNER],[LM.L_EYE_INNER,LM.L_EYE],[LM.L_EYE,LM.L_EYE_OUTER],[LM.L_EYE_OUTER,LM.L_EAR],
      [LM.NOSE, LM.R_EYE_INNER],[LM.R_EYE_INNER,LM.R_EYE],[LM.R_EYE,LM.R_EYE_OUTER],[LM.R_EYE_OUTER,LM.R_EAR],
      [LM.MOUTH_L, LM.MOUTH_R],
      [LM.L_SHOULDER, LM.R_SHOULDER],
      [LM.L_SHOULDER, LM.L_ELBOW],[LM.L_ELBOW, LM.L_WRIST],
      [LM.R_SHOULDER, LM.R_ELBOW],[LM.R_ELBOW, LM.R_WRIST],
      [LM.L_WRIST, LM.L_PINKY],[LM.L_WRIST, LM.L_INDEX],[LM.L_WRIST, LM.L_THUMB],
      [LM.R_WRIST, LM.R_PINKY],[LM.R_WRIST, LM.R_INDEX],[LM.R_WRIST, LM.R_THUMB],
      [LM.L_SHOULDER, LM.L_HIP],[LM.R_SHOULDER, LM.R_HIP],[LM.L_HIP, LM.R_HIP],
      [LM.L_HIP, LM.L_KNEE],[LM.L_KNEE, LM.L_ANKLE],[LM.L_ANKLE, LM.L_HEEL],[LM.L_HEEL, LM.L_FOOT],
      [LM.R_HIP, LM.R_KNEE],[LM.R_KNEE, LM.R_ANKLE],[LM.R_ANKLE, LM.R_HEEL],[LM.R_HEEL, LM.R_FOOT],
    ];

    // Segment colours
    const segColor = (a: number, b: number): string => {
      if ((a <= LM.R_EAR) || (b <= LM.R_EAR)) return 'rgba(255,220,60,0.8)';  // face: gold
      if ((a === LM.L_SHOULDER || b === LM.L_SHOULDER) && a >= LM.L_SHOULDER && b <= LM.L_WRIST + 5) return 'rgba(50,220,255,0.8)'; // left arm: cyan
      if (a >= LM.R_SHOULDER && b <= LM.R_WRIST + 5) return 'rgba(50,220,255,0.8)'; // right arm
      if ((a === LM.L_SHOULDER || b === LM.L_SHOULDER || a === LM.R_SHOULDER || b === LM.R_SHOULDER) && Math.max(a, b) <= LM.R_HIP) return 'rgba(180,80,255,0.8)'; // torso
      return 'rgba(80,255,120,0.8)'; // legs: green
    };

    const pose = landmarks[0];

    // Draw bones
    for (const [a, b] of CONNECTIONS) {
      const pa = pose[a], pb = pose[b];
      if (!pa || !pb) continue;
      const visOk = (pa.visibility ?? 1) > 0.3 && (pb.visibility ?? 1) > 0.3;
      if (!visOk) continue;
      ctx.beginPath();
      ctx.moveTo(pa.x * W, pa.y * H);
      ctx.lineTo(pb.x * W, pb.y * H);
      ctx.strokeStyle = segColor(a, b);
      ctx.lineWidth = 2.5;
      ctx.shadowColor = ctx.strokeStyle;
      ctx.shadowBlur = 6;
      ctx.stroke();
    }
    ctx.shadowBlur = 0;

    // Draw joints
    for (let i = 0; i < pose.length; i++) {
      const p = pose[i];
      if (!p || (p.visibility ?? 1) < 0.3) continue;
      const x = p.x * W, y = p.y * H;
      let color: string;
      if (i <= LM.R_EAR) color = '#FFD700';                 // face
      else if (i <= LM.R_THUMB) color = '#00DFFF';          // arms/hands
      else if (i <= LM.R_HIP) color = '#CC55FF';            // torso/hips
      else color = '#44FF77';                                 // legs

      ctx.beginPath();
      ctx.arc(x, y, i <= LM.MOUTH_R ? 3 : 5, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.shadowColor = color;
      ctx.shadowBlur = 10;
      ctx.fill();
    }
    ctx.shadowBlur = 0;
  }, [canvasRef, videoRef]);

  // ── Main video processing loop ─────────────────────────────────────────────
  const processVideo = useCallback(() => {
    if (!isStreamingRef.current || !videoRef.current || !landmarkerRef.current) return;
    const video = videoRef.current;

    // FPS counter
    frameCountRef.current++;
    const now = performance.now();
    if (now - lastFpsRef.current >= 1000) {
      const fps = Math.round((frameCountRef.current * 1000) / (now - lastFpsRef.current));
      setState(s => ({ ...s, fps }));
      frameCountRef.current = 0;
      lastFpsRef.current = now;
    }

    if (video.currentTime !== lastTimeRef.current && video.readyState >= 2) {
      lastTimeRef.current = video.currentTime;
      try {
        const results = landmarkerRef.current.detectForVideo(video, now);
        if (results.landmarks?.length) {
          drawOverlay(results.landmarks);

          // Extract features and push to history
          const features = extractFeatures(results.landmarks[0]);
          if (features) {
            historyRef.current.push(features);
            if (historyRef.current.length > HISTORY_LEN) historyRef.current.shift();
          }

          if (historyRef.current.length >= 3) {
            const raw = computeRawScores();

            // Exponential moving average smoothing (alpha=0.35 for responsiveness)
            const ALPHA = 0.35;
            raw.forEach((v, name) => {
              const prev = smoothedRef.current.get(name) ?? 0;
              smoothedRef.current.set(name, prev * (1 - ALPHA) + v * ALPHA);
            });

            // Build score array and apply softmax for proper probability distribution
            const entries = ALL_ACTIONS.map(a => ({
              actionName: a.name,
              category: a.category,
              rawScore: smoothedRef.current.get(a.name) ?? 0,
            }));

            const rawArr = entries.map(e => e.rawScore);
            const probs  = softmax(rawArr, 0.12);

            const ranked = entries
              .map((e, i) => ({ ...e, confidence: probs[i] }))
              .sort((a, b) => b.confidence - a.confidence)
              .slice(0, 5)
              .map((e, i) => ({ actionName: e.actionName, category: e.category, confidence: e.confidence, rank: i + 1 }));

            setState(s => ({ ...s, predictions: ranked }));
          }
        }
      } catch (e) {
        console.warn('Detection frame error:', e);
      }
    }

    requestRef.current = requestAnimationFrame(processVideo);
  }, [drawOverlay, extractFeatures, computeRawScores]);

  // ── Streaming effect ───────────────────────────────────────────────────────
  useEffect(() => {
    isStreamingRef.current = state.isStreaming;
    if (state.isStreaming && state.isLoaded) {
      requestRef.current = requestAnimationFrame(processVideo);
    } else {
      cancelAnimationFrame(requestRef.current);
      if (canvasRef.current) {
        const ctx = canvasRef.current.getContext('2d');
        ctx?.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
      }
    }
    return () => cancelAnimationFrame(requestRef.current);
  }, [state.isStreaming, state.isLoaded, processVideo, canvasRef]);

  // ── Camera toggle ──────────────────────────────────────────────────────────
  const toggleCamera = async () => {
    if (state.isStreaming) {
      streamRef.current?.getTracks().forEach(t => t.stop());
      streamRef.current = null;
      if (videoRef.current) videoRef.current.srcObject = null;
      historyRef.current = [];
      smoothedRef.current.forEach((_, k) => smoothedRef.current.set(k, 0));
      setState(s => ({ ...s, isStreaming: false, fps: 0, predictions: [] }));
    } else {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' }
        });
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.onloadedmetadata = () => {
            videoRef.current?.play();
            setState(s => ({ ...s, isStreaming: true, error: null }));
          };
        }
      } catch {
        setState(s => ({ ...s, error: 'Camera access denied. Please allow camera access and try again.' }));
      }
    }
  };

  return { ...state, toggleCamera };
}
