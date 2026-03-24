import React, { useRef, useEffect, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { usePoseEngine } from '@/hooks/use-pose-engine';
import { useCreateSession, useSavePrediction, type Prediction, useListSessions, useGetSession } from '@workspace/api-client-react';
import { Activity, Camera, CameraOff, AlertTriangle, Play, Square, Server, Database } from 'lucide-react';
import { ActionButton } from '@/components/ui/action-button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Progress } from '@/components/ui/progress';
import { formatTime } from '@/lib/utils';
import { BarChart, Bar, XAxis, YAxis, ResponsiveContainer, Cell } from 'recharts';

export default function Dashboard() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  
  const { isLoaded, isStreaming, error, fps, predictions, loadingStatus, toggleCamera } = usePoseEngine(videoRef, canvasRef);
  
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

  const formatTitleCase = (str: string) => {
    return str.replace(/_/g, ' ').replace(/\w\S*/g, (txt) => txt.charAt(0).toUpperCase() + txt.substring(1).toLowerCase());
  };

  return (
    <div className="min-h-screen bg-background text-foreground flex flex-col font-sans">
      {/* Top Navigation Bar */}
      <header className="border-b bg-card/50 backdrop-blur-lg sticky top-0 z-50">
        <div className="max-w-[1600px] mx-auto px-4 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="bg-primary/10 p-2 rounded-lg text-primary">
              <Activity className="w-6 h-6" />
            </div>
            <div>
              <h1 className="text-lg font-semibold text-foreground">Pre-Action Detection</h1>
              <p className="text-xs text-muted-foreground">Enterprise Video Analytics</p>
            </div>
          </div>

          <div className="flex items-center gap-6">
            <div className="hidden md:flex items-center gap-3 text-sm text-muted-foreground border-r border-border pr-6">
              <span className="flex items-center gap-1.5">
                <div className={`w-2 h-2 rounded-full ${isLoaded ? 'bg-success' : 'bg-muted animate-pulse'}`}></div>
                {isLoaded ? 'Online' : 'Loading...'}
              </span>
              <span>•</span>
              <span className="flex items-center gap-1">
                <Database className="w-3.5 h-3.5" />
                Session #{sessionId ? sessionId : '---'}
              </span>
            </div>

            <div className="flex items-center gap-4">
              {error && (
                <div className="flex items-center gap-2 text-destructive text-sm bg-destructive/10 px-3 py-1.5 rounded-md border border-destructive/20">
                  <AlertTriangle className="w-4 h-4" />
                  {error}
                </div>
              )}
              
              <ActionButton 
                variant={isStreaming ? "destructive" : "default"}
                onClick={toggleCamera}
                disabled={!isLoaded}
                className="shadow-sm"
              >
                {isStreaming ? (
                  <><Square className="w-4 h-4 fill-current" /> Stop Camera</>
                ) : (
                  <><Camera className="w-4 h-4" /> Start Camera</>
                )}
              </ActionButton>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content Grid */}
      <main className="flex-1 p-4 md:p-6 grid grid-cols-1 lg:grid-cols-12 gap-6 max-w-[1600px] mx-auto w-full">
        
        {/* Left Col: Camera Feed */}
        <div className="lg:col-span-8 flex flex-col gap-6">
          <Card className={`relative overflow-hidden transition-colors duration-300 ${isEmergency ? 'border-destructive ring-1 ring-destructive' : 'border-border shadow-sm'}`}>
            <CardHeader className="py-3 px-4 border-b bg-muted/30">
              <div className="flex items-center justify-between">
                <CardTitle className="text-sm font-medium flex items-center gap-2">
                  <Camera className="w-4 h-4 text-muted-foreground" /> Live Feed
                </CardTitle>
                <div className="flex items-center gap-4 text-sm font-medium">
                  <span className={fps < 20 ? 'text-destructive font-mono' : 'text-muted-foreground font-mono'}>{fps.toString().padStart(2, '0')} fps</span>
                  {isStreaming ? (
                    <span className="flex items-center gap-1.5 text-destructive">
                      <div className="w-2 h-2 rounded-full bg-destructive animate-pulse" />
                      Recording
                    </span>
                  ) : (
                    <span className="text-muted-foreground">Standby</span>
                  )}
                </div>
              </div>
            </CardHeader>
            <div className="relative aspect-video bg-zinc-950 flex items-center justify-center overflow-hidden">
              {!isStreaming && (
                <div className="absolute inset-0 flex flex-col items-center justify-center text-muted-foreground z-20 bg-card/50 backdrop-blur-sm">
                  <CameraOff className="w-12 h-12 mb-3 opacity-50" />
                  <p className="text-sm font-medium">Camera Offline — click Start Camera to begin</p>
                </div>
              )}
              
              <video 
                ref={videoRef} 
                className="absolute inset-0 w-full h-full object-cover"
                playsInline 
                muted 
              />
              <canvas 
                ref={canvasRef} 
                className="absolute inset-0 w-full h-full object-cover z-10"
              />

              {/* Emergency Alert Overlay */}
              <AnimatePresence>
                {isEmergency && (
                  <motion.div 
                    initial={{ opacity: 0 }}
                    animate={{ opacity: [0.1, 0.2, 0.1] }}
                    exit={{ opacity: 0 }}
                    transition={{ repeat: Infinity, duration: 0.5 }}
                    className="absolute inset-0 bg-destructive mix-blend-overlay z-20 pointer-events-none"
                  />
                )}
              </AnimatePresence>
            </div>
            {isEmergency && (
              <div className="absolute bottom-0 left-0 right-0 bg-destructive text-destructive-foreground flex items-center justify-center gap-2 font-medium py-2 z-30 shadow-lg">
                <AlertTriangle className="w-5 h-5" />
                Critical action detected: {formatTitleCase(topPrediction.actionName)}
              </div>
            )}
          </Card>

          {/* Bottom Chart */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <Card className="shadow-sm">
              <CardHeader className="py-4">
                <CardTitle className="text-sm font-medium flex items-center gap-2">
                  <Activity className="w-4 h-4 text-muted-foreground" /> Action Categories
                </CardTitle>
              </CardHeader>
              <CardContent className="h-48 pt-0">
                {chartData.length > 0 ? (
                   <ResponsiveContainer width="100%" height="100%">
                   <BarChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                     <XAxis dataKey="name" stroke="hsl(var(--muted-foreground))" fontSize={11} tickLine={false} axisLine={false} />
                     <YAxis stroke="hsl(var(--muted-foreground))" fontSize={11} tickLine={false} axisLine={false} />
                     <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                       {chartData.map((entry, index) => (
                         <Cell key={`cell-${index}`} fill={`hsl(var(--chart-${(index % 5) + 1}))`} />
                       ))}
                     </Bar>
                   </BarChart>
                 </ResponsiveContainer>
                ) : (
                  <div className="h-full flex items-center justify-center text-sm text-muted-foreground">
                    No data gathered
                  </div>
                )}
              </CardContent>
            </Card>

            <Card className="shadow-sm">
              <CardHeader className="py-4">
                <CardTitle className="text-sm font-medium flex items-center gap-2">
                  <Server className="w-4 h-4 text-muted-foreground" /> System Status
                </CardTitle>
              </CardHeader>
              <CardContent className="pt-0">
                <div className="space-y-4 text-sm">
                  <div className="flex justify-between items-center border-b pb-2">
                    <span className="text-muted-foreground">Engine</span>
                    <span className={isLoaded ? "text-success font-medium" : "text-amber-500 font-medium animate-pulse"}>{isLoaded ? 'Optimal' : loadingStatus}</span>
                  </div>
                  <div className="flex justify-between items-center border-b pb-2">
                    <span className="text-muted-foreground">Events Logged</span>
                    <span className="font-mono font-medium">{eventHistory.length}</span>
                  </div>
                  <div className="flex justify-between items-center pb-2">
                    <span className="text-muted-foreground">Min Confidence</span>
                    <span className="font-mono font-medium">70.0%</span>
                  </div>
                </div>
              </CardContent>
            </Card>
          </div>
        </div>

        {/* Right Col: Readouts */}
        <div className="lg:col-span-4 flex flex-col gap-6">
          
          {/* Primary Prediction */}
          <Card className={`overflow-hidden shadow-sm transition-colors duration-300 ${topPrediction && topPrediction.confidence > 0.7 ? 'border-primary/50 bg-primary/5' : 'border-border'}`}>
            <CardHeader className="py-3 px-4 border-b bg-card">
              <CardTitle className="text-sm font-medium flex items-center justify-between">
                <span>Primary Prediction</span>
                {isStreaming && <span className="text-primary text-xs font-medium animate-pulse flex items-center gap-1.5"><div className="w-1.5 h-1.5 rounded-full bg-primary" /> Live</span>}
              </CardTitle>
            </CardHeader>
            <CardContent className="p-6 relative bg-card">
              <AnimatePresence mode="wait">
                {topPrediction ? (
                  <motion.div 
                    key={topPrediction.actionName}
                    initial={{ opacity: 0, y: 5 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -5 }}
                    className="space-y-5"
                  >
                    <div>
                      <div className="inline-block px-2.5 py-1 mb-3 text-xs font-medium rounded-full bg-muted text-muted-foreground border border-border">
                        {topPrediction.category}
                      </div>
                      <div className="text-2xl font-semibold leading-tight text-foreground">
                        {formatTitleCase(topPrediction.actionName)}
                      </div>
                    </div>
                    
                    <div className="space-y-2 pt-2">
                      <div className="flex justify-between text-sm">
                        <span className="text-muted-foreground font-medium">Confidence</span>
                        <span className={`font-mono font-medium ${topPrediction.confidence > 0.7 ? 'text-primary' : 'text-foreground'}`}>
                          {(topPrediction.confidence * 100).toFixed(1)}%
                        </span>
                      </div>
                      <Progress 
                        value={topPrediction.confidence * 100} 
                        indicatorColor={topPrediction.confidence > 0.8 ? "bg-primary" : topPrediction.confidence > 0.5 ? "bg-accent" : "bg-muted-foreground"} 
                        className="h-2"
                      />
                    </div>
                  </motion.div>
                ) : (
                  <div className="h-[120px] flex items-center justify-center text-sm text-muted-foreground">
                    Waiting for detection...
                  </div>
                )}
              </AnimatePresence>
            </CardContent>
          </Card>

          {/* Sub Predictions */}
          <Card className="shadow-sm flex-1 max-h-[300px] flex flex-col">
             <CardHeader className="py-3 px-4 border-b">
              <CardTitle className="text-sm font-medium">Alternative Predictions</CardTitle>
            </CardHeader>
            <CardContent className="p-4 overflow-y-auto space-y-4 flex-1">
              {predictions.slice(1).map((pred, i) => (
                <div key={`${pred.actionName}-${i}`} className="space-y-1.5 group">
                  <div className="flex justify-between items-baseline text-sm">
                    <span className="text-foreground font-medium group-hover:text-primary transition-colors">
                      {formatTitleCase(pred.actionName)}
                    </span>
                    <span className="font-mono text-xs text-muted-foreground">{(pred.confidence * 100).toFixed(1)}%</span>
                  </div>
                  <Progress value={pred.confidence * 100} indicatorColor="bg-primary/60" className="h-1.5" />
                </div>
              ))}
              {predictions.length === 0 && (
                 <div className="h-full flex items-center justify-center text-sm text-muted-foreground">
                 No alternative data
               </div>
              )}
            </CardContent>
          </Card>

          {/* Event History Timeline */}
          <Card className="shadow-sm flex-1 flex flex-col max-h-[400px]">
            <CardHeader className="py-3 px-4 border-b">
              <CardTitle className="text-sm font-medium">Detection History</CardTitle>
            </CardHeader>
            <CardContent className="p-4 overflow-y-auto space-y-3 flex-1">
              <AnimatePresence initial={false}>
                {eventHistory.map((event) => (
                  <motion.div 
                    key={event.id}
                    initial={{ opacity: 0, x: -10 }}
                    animate={{ opacity: 1, x: 0 }}
                    className="flex items-start gap-3 p-3 rounded-lg bg-muted/30 border-l-4 border-primary border-y border-r border-y-border border-r-border hover:bg-muted/50 transition-colors"
                  >
                    <div className="font-mono text-xs text-muted-foreground mt-0.5 whitespace-nowrap">
                      {formatTime(event.detectedAt)}
                    </div>
                    <div className="flex-1 min-w-0">
                      <div className="text-sm font-medium text-foreground truncate">{formatTitleCase(event.actionName)}</div>
                      <div className="text-xs text-muted-foreground mt-0.5">{event.category} • {(event.confidence * 100).toFixed(0)}%</div>
                    </div>
                  </motion.div>
                ))}
              </AnimatePresence>
              {eventHistory.length === 0 && (
                <div className="h-full flex items-center justify-center text-sm text-muted-foreground">
                  Waiting for events...
                </div>
              )}
            </CardContent>
          </Card>

        </div>
      </main>
    </div>
  );
}
