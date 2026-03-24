import React, { useRef, useEffect, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { usePoseEngine } from '@/hooks/use-pose-engine';
import { useCreateSession, useSavePrediction, type Prediction, useListSessions, useGetSession } from '@workspace/api-client-react';
import { Activity, Camera, CameraOff, AlertTriangle, Play, Square, Crosshair, Server, Database } from 'lucide-react';
import { ActionButton } from '@/components/ui/action-button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Progress } from '@/components/ui/progress';
import { formatTime } from '@/lib/utils';
import { BarChart, Bar, XAxis, YAxis, ResponsiveContainer, Cell } from 'recharts';

export default function Dashboard() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  
  const { isLoaded, isStreaming, error, fps, predictions, toggleCamera } = usePoseEngine(videoRef, canvasRef);
  
  const [sessionId, setSessionId] = useState<number | null>(null);
  const [eventHistory, setEventHistory] = useState<Prediction[]>([]);
  const lastSavedActionRef = useRef<string>("");
  const lastSavedTimeRef = useRef<number>(0);

  // API Hooks
  const createSession = useCreateSession();
  const savePrediction = useSavePrediction();
  
  // Create session on mount
  useEffect(() => {
    createSession.mutate({ data: { name: `Session ${new Date().toLocaleDateString()}` } }, {
      onSuccess: (data) => setSessionId(data.id)
    });
  }, []);

  // Handle saving high confidence predictions
  useEffect(() => {
    if (!sessionId || predictions.length === 0) return;

    const topPred = predictions[0];
    const now = performance.now();
    
    // Thresholds: confidence > 70%, different from last action, at least 1s gap
    if (topPred.confidence > 0.70 && 
        (topPred.actionName !== lastSavedActionRef.current || now - lastSavedTimeRef.current > 3000)) {
        
      lastSavedActionRef.current = topPred.actionName;
      lastSavedTimeRef.current = now;

      savePrediction.mutate({
        sessionId,
        data: {
          actionName: topPred.actionName,
          category: topPred.category,
          confidence: topPred.confidence,
          topPredictions: predictions
        }
      }, {
        onSuccess: (newPrediction) => {
          setEventHistory(prev => [newPrediction, ...prev].slice(0, 50));
        }
      });
    }
  }, [predictions, sessionId]);

  const topPrediction = predictions[0];
  const isEmergency = topPrediction?.category === "Emergency & Safety Actions" && topPrediction?.confidence > 0.6;

  // Chart data
  const categoryCounts = eventHistory.reduce((acc, curr) => {
    acc[curr.category] = (acc[curr.category] || 0) + 1;
    return acc;
  }, {} as Record<string, number>);

  const chartData = Object.entries(categoryCounts)
    .map(([name, count]) => ({ name: name.split(' ')[0], count, fullName: name }))
    .sort((a, b) => b.count - a.count)
    .slice(0, 5);

  return (
    <div className="min-h-screen bg-background text-foreground flex flex-col font-sans">
      {/* Top Navigation Bar */}
      <header className="border-b border-border/50 bg-card/50 backdrop-blur-lg sticky top-0 z-50">
        <div className="max-w-[1600px] mx-auto px-4 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="relative">
              <Crosshair className="w-8 h-8 text-primary animate-[spin_10s_linear_infinite]" />
              <div className="absolute inset-0 bg-primary/20 blur-md rounded-full"></div>
            </div>
            <div>
              <h1 className="text-xl font-display font-bold tracking-widest text-glow">PRE-ACTION<span className="text-white/50">.SYS</span></h1>
              <div className="flex items-center gap-2 text-xs font-mono text-muted-foreground">
                <span className="flex items-center gap-1">
                  <div className={`w-2 h-2 rounded-full ${isLoaded ? 'bg-success shadow-[0_0_8px_var(--color-success)]' : 'bg-muted animate-pulse'}`}></div>
                  {isLoaded ? 'ENGINE_ONLINE' : 'BOOTING_CORE'}
                </span>
                <span>|</span>
                <span className="flex items-center gap-1">
                  <Database className="w-3 h-3" />
                  SID:{sessionId ? sessionId.toString().padStart(4, '0') : '----'}
                </span>
              </div>
            </div>
          </div>

          <div className="flex items-center gap-4">
            {error && (
              <div className="flex items-center gap-2 text-destructive text-sm font-mono bg-destructive/10 px-3 py-1.5 rounded-md border border-destructive/30">
                <AlertTriangle className="w-4 h-4" />
                {error}
              </div>
            )}
            
            <ActionButton 
              variant={isStreaming ? "destructive" : "default"}
              onClick={toggleCamera}
              disabled={!isLoaded}
            >
              {isStreaming ? (
                <><Square className="w-4 h-4 fill-current" /> HALT CAPTURE</>
              ) : (
                <><Camera className="w-4 h-4" /> INIT FEED</>
              )}
            </ActionButton>
          </div>
        </div>
      </header>

      {/* Main Content Grid */}
      <main className="flex-1 p-4 md:p-6 grid grid-cols-1 lg:grid-cols-12 gap-6 max-w-[1600px] mx-auto w-full">
        
        {/* Left Col: Camera Feed */}
        <div className="lg:col-span-8 flex flex-col gap-6">
          <Card className={`relative overflow-hidden border-2 transition-colors duration-300 ${isEmergency ? 'border-destructive shadow-[0_0_30px_var(--color-destructive)]' : 'border-border'}`}>
            <CardHeader className="pb-2 border-b border-white/5 bg-black/20">
              <div className="flex items-center justify-between">
                <CardTitle className="text-sm text-muted-foreground flex items-center gap-2">
                  <CameraOff className="w-4 h-4" /> LIVE FEED_01
                </CardTitle>
                <div className="flex items-center gap-4 font-mono text-xs">
                  <span className={fps < 20 ? 'text-destructive' : 'text-success'}>FPS: {fps.toString().padStart(2, '0')}</span>
                  <span className="text-primary tracking-widest">{isStreaming ? 'REC REC REC' : 'STANDBY'}</span>
                </div>
              </div>
            </CardHeader>
            <div className="relative aspect-video bg-black flex items-center justify-center overflow-hidden">
              {!isStreaming && (
                <div className="absolute inset-0 flex flex-col items-center justify-center text-muted-foreground z-20">
                  <CameraOff className="w-16 h-16 mb-4 opacity-50" />
                  <p className="font-mono text-sm tracking-widest">FEED OFFLINE</p>
                </div>
              )}
              
              <video 
                ref={videoRef} 
                className="absolute inset-0 w-full h-full object-cover opacity-80"
                playsInline 
                muted 
              />
              <canvas 
                ref={canvasRef} 
                className="absolute inset-0 w-full h-full object-cover z-10"
              />
              
              {/* Scanline overlay */}
              {isStreaming && <div className="scanline"></div>}

              {/* Emergency Alert Overlay */}
              <AnimatePresence>
                {isEmergency && (
                  <motion.div 
                    initial={{ opacity: 0 }}
                    animate={{ opacity: [0.1, 0.3, 0.1] }}
                    exit={{ opacity: 0 }}
                    transition={{ repeat: Infinity, duration: 0.5 }}
                    className="absolute inset-0 bg-destructive mix-blend-overlay z-20 pointer-events-none"
                  />
                )}
              </AnimatePresence>
            </div>
            {isEmergency && (
              <div className="absolute bottom-0 left-0 right-0 bg-destructive text-destructive-foreground text-center font-display font-bold py-1 z-30 animate-pulse tracking-widest">
                CRITICAL ACTION DETECTED: {topPrediction.actionName.toUpperCase().replace(/_/g, ' ')}
              </div>
            )}
          </Card>

          {/* Bottom Chart */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <Card className="glass-panel">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm text-muted-foreground flex items-center gap-2">
                  <Activity className="w-4 h-4" /> CATEGORY DISTRIBUTION
                </CardTitle>
              </CardHeader>
              <CardContent className="h-48">
                {chartData.length > 0 ? (
                   <ResponsiveContainer width="100%" height="100%">
                   <BarChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                     <XAxis dataKey="name" stroke="hsl(var(--muted-foreground))" fontSize={10} tickLine={false} axisLine={false} />
                     <YAxis stroke="hsl(var(--muted-foreground))" fontSize={10} tickLine={false} axisLine={false} />
                     <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                       {chartData.map((entry, index) => (
                         <Cell key={`cell-${index}`} fill={`hsl(var(--chart-${(index % 5) + 1}))`} />
                       ))}
                     </Bar>
                   </BarChart>
                 </ResponsiveContainer>
                ) : (
                  <div className="h-full flex items-center justify-center font-mono text-xs text-muted-foreground">
                    NO DATA GATHERED
                  </div>
                )}
              </CardContent>
            </Card>

            <Card className="glass-panel border-primary/20">
              <CardHeader className="pb-2">
                <CardTitle className="text-sm text-primary flex items-center gap-2">
                  <Server className="w-4 h-4" /> SYSTEM STATUS
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="space-y-4 font-mono text-sm">
                  <div className="flex justify-between items-center border-b border-border/50 pb-2">
                    <span className="text-muted-foreground">ENGINE_STATE</span>
                    <span className={isLoaded ? "text-success" : "text-destructive"}>{isLoaded ? 'OPTIMAL' : 'INITIALIZING'}</span>
                  </div>
                  <div className="flex justify-between items-center border-b border-border/50 pb-2">
                    <span className="text-muted-foreground">SESSION_EVENTS</span>
                    <span className="text-white">{eventHistory.length}</span>
                  </div>
                  <div className="flex justify-between items-center pb-2">
                    <span className="text-muted-foreground">CONFIDENCE_THRES</span>
                    <span className="text-primary">0.70</span>
                  </div>
                </div>
              </CardContent>
            </Card>
          </div>
        </div>

        {/* Right Col: Readouts */}
        <div className="lg:col-span-4 flex flex-col gap-6">
          
          {/* Primary Prediction */}
          <Card className={`overflow-hidden border-2 ${topPrediction && topPrediction.confidence > 0.7 ? 'border-primary shadow-[0_0_20px_var(--color-primary)]' : 'border-border/50'}`}>
            <CardHeader className="bg-black/40 border-b border-white/5">
              <CardTitle className="text-xs text-muted-foreground tracking-widest flex items-center justify-between">
                <span>PRIMARY_VECTOR</span>
                <span className="text-primary animate-pulse">LIVE</span>
              </CardTitle>
            </CardHeader>
            <CardContent className="pt-6 relative">
              <AnimatePresence mode="wait">
                {topPrediction ? (
                  <motion.div 
                    key={topPrediction.actionName}
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -10 }}
                    className="space-y-4"
                  >
                    <div>
                      <div className="text-[10px] text-primary mb-1 uppercase tracking-widest font-mono">
                        {topPrediction.category}
                      </div>
                      <div className={`text-3xl font-display font-bold leading-tight uppercase ${topPrediction.confidence > 0.8 ? 'text-glow text-white' : 'text-white/80'}`}>
                        {topPrediction.actionName.replace(/_/g, ' ')}
                      </div>
                    </div>
                    
                    <div className="space-y-2 pt-4">
                      <div className="flex justify-between font-mono text-sm">
                        <span className="text-muted-foreground">PROBABILITY</span>
                        <span className={topPrediction.confidence > 0.7 ? 'text-primary' : 'text-white'}>
                          {(topPrediction.confidence * 100).toFixed(1)}%
                        </span>
                      </div>
                      <Progress 
                        value={topPrediction.confidence * 100} 
                        indicatorColor={topPrediction.confidence > 0.8 ? "bg-primary" : topPrediction.confidence > 0.5 ? "bg-accent" : "bg-muted-foreground"} 
                        className="h-3"
                      />
                    </div>
                  </motion.div>
                ) : (
                  <div className="h-32 flex items-center justify-center font-mono text-sm text-muted-foreground">
                    AWAITING SUBJECT...
                  </div>
                )}
              </AnimatePresence>
            </CardContent>
          </Card>

          {/* Sub Predictions */}
          <Card className="glass-panel flex-1 max-h-[400px] flex flex-col">
             <CardHeader className="pb-2 border-b border-white/5">
              <CardTitle className="text-xs text-muted-foreground tracking-widest">SUB_VECTORS (TOP 5)</CardTitle>
            </CardHeader>
            <CardContent className="pt-4 overflow-y-auto space-y-4 flex-1">
              {predictions.slice(1).map((pred, i) => (
                <div key={`${pred.actionName}-${i}`} className="space-y-1 group">
                  <div className="flex justify-between items-baseline font-mono">
                    <span className="text-xs text-white/70 uppercase group-hover:text-primary transition-colors">
                      {pred.actionName.replace(/_/g, ' ')}
                    </span>
                    <span className="text-[10px] text-muted-foreground">{(pred.confidence * 100).toFixed(1)}%</span>
                  </div>
                  <Progress value={pred.confidence * 100} indicatorColor="bg-primary/50" className="h-1 bg-white/5" />
                </div>
              ))}
              {predictions.length === 0 && (
                 <div className="h-full flex items-center justify-center font-mono text-xs text-white/20">
                 NO DATA
               </div>
              )}
            </CardContent>
          </Card>

          {/* Event History Timeline */}
          <Card className="glass-panel flex-1 flex flex-col max-h-[400px]">
            <CardHeader className="pb-2 border-b border-white/5">
              <CardTitle className="text-xs text-muted-foreground tracking-widest">EVENT_LOG</CardTitle>
            </CardHeader>
            <CardContent className="pt-4 overflow-y-auto space-y-3 flex-1 font-mono text-xs">
              <AnimatePresence initial={false}>
                {eventHistory.map((event) => (
                  <motion.div 
                    key={event.id}
                    initial={{ opacity: 0, x: -20 }}
                    animate={{ opacity: 1, x: 0 }}
                    className="flex items-start gap-3 p-2 rounded bg-black/20 border border-white/5 hover:border-primary/30 transition-colors"
                  >
                    <div className="text-primary mt-0.5">
                      {formatTime(event.detectedAt)}
                    </div>
                    <div>
                      <div className="text-white uppercase">{event.actionName.replace(/_/g, ' ')}</div>
                      <div className="text-[9px] text-muted-foreground">{event.category} • {(event.confidence * 100).toFixed(0)}%</div>
                    </div>
                  </motion.div>
                ))}
              </AnimatePresence>
              {eventHistory.length === 0 && (
                <div className="h-full flex items-center justify-center text-white/20">
                  AWAITING EVENTS...
                </div>
              )}
            </CardContent>
          </Card>

        </div>
      </main>
    </div>
  );
}
