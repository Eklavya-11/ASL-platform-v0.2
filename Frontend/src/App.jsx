import React, { useState, useEffect, useRef } from "react";
import ThreeAvatar from "./components/ThreeAvatar";
import DemoPanel from "./components/DemoMode/DemoPanel";
const BACKEND_URL = "http://localhost:8000";
const PREDICT_INTERVAL_MS = 50; // 8-10 Hz for fluid tracking
const TARGET_WIDTH = 640;
const TARGET_HEIGHT = 480;

const SUPPORTED_SIGNS = ["HELLO", "YES", "NO", "PLEASE", "THANK_YOU"];

// Joint connections mapping for skeleton rendering
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],        // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],        // Index Finger
  [5, 9], [9, 10], [10, 11], [11, 12],   // Middle Finger
  [9, 13], [13, 14], [14, 15], [15, 16], // Ring Finger
  [13, 17], [17, 18], [18, 19], [19, 20],// Pinky
  [0, 17]                                // Palm base
];

function App() {
  // Connection and system states
  const [isApiOnline, setIsApiOnline] = useState(false);
  const [modelLoaded, setModelLoaded] = useState(false);
  const [modelPath, setModelPath] = useState("");
  const [webcamActive, setWebcamActive] = useState(false);
  const [webcamError, setWebcamError] = useState("");
  const [statusMessage, setStatusMessage] = useState("Connecting to backend...");
  
  // Demo Mode
  const [demoMode, setDemoMode] = useState(false);

  // Recognition States
  const [prediction, setPrediction] = useState("NO_HAND");
  const [confidence, setConfidence] = useState(0.0);
  const [glossSequence, setGlossSequence] = useState([]);
  const [translatedSentence, setTranslatedSentence] = useState("");
  const [predictionHistory, setPredictionHistory] = useState([]);

  // Avatar Guide States
  const [selectedGuideSign, setSelectedGuideSign] = useState("HELLO");
  const [avatarFrames, setAvatarFrames] = useState([]);
  const [avatarLoading, setAvatarLoading] = useState(false);
  const [textInput, setTextInput] = useState("");
  const [selectedLang, setSelectedLang] = useState("ASL");

  // References
  const videoRef = useRef(null);
  const webcamCanvasRef = useRef(null);
  const offscreenCanvasRef = useRef(null);
  const activeLoopRef = useRef(false);
  const lastLoggedSignRef = useRef("");

  // Poll backend health
  const checkBackendHealth = async () => {
    try {
      const response = await fetch(`${BACKEND_URL}/health`);
      if (response.ok) {
        const data = await response.json();
        setIsApiOnline(true);
        setModelLoaded(data.model_loaded);
        setModelPath(data.model_path);
        if (data.model_loaded) {
          setStatusMessage("ASL Core engines active. Open webcam to recognize signs.");
        } else {
          setStatusMessage("WARNING: Backend online, but Random Forest model is untrained. Run train.py.");
        }
      } else {
        setIsApiOnline(false);
        setStatusMessage("FastAPI server returned error status. Check backend logs.");
      }
    } catch (err) {
      setIsApiOnline(false);
      setStatusMessage("Backend server offline. Start uvicorn server on port 8000.");
    }
  };

  useEffect(() => {
    checkBackendHealth();
    const interval = setInterval(checkBackendHealth, 5000);
    return () => clearInterval(interval);
  }, []);

  // Fetch Avatar Guide skeletal animation
  const fetchAvatarAnimation = async (sign) => {
    if (!isApiOnline) return;
    setAvatarLoading(true);
    try {
      const response = await fetch(`${BACKEND_URL}/avatar/animate?sign=${sign}`);
      if (response.ok) {
        const data = await response.json();
        setAvatarFrames(data.frames);
      }
    } catch (err) {
      console.error("Failed to load avatar guide:", err);
    } finally {
      setAvatarLoading(false);
    }
  };

  // Trigger guide load when selected sign or API availability changes
  useEffect(() => {
    fetchAvatarAnimation(selectedGuideSign);
  }, [selectedGuideSign, isApiOnline]);

  const handleTextToSignSubmit = async (e) => {
    e.preventDefault();
    if (!textInput.trim() || !isApiOnline) return;
    setAvatarLoading(true);
    try {
      const response = await fetch(`${BACKEND_URL}/translate_to_signs`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: textInput })
      });
      if (response.ok) {
        const data = await response.json();
        let allFrames = [];
        for (const sign of data.signs) {
           const animRes = await fetch(`${BACKEND_URL}/avatar/animate?sign=${sign}`);
           if (animRes.ok) {
             const animData = await animRes.json();
             allFrames = allFrames.concat(animData.frames);
           }
        }
        setAvatarFrames(allFrames);
        setSelectedGuideSign(data.signs.join(" "));
      }
    } catch (err) {
      console.error("Text to sign error:", err);
    } finally {
      setAvatarLoading(false);
    }
  };

  // Request natural translation from backend whenever sequence changes
  const translateSequence = async (sequence) => {
    if (sequence.length === 0) {
      setTranslatedSentence("");
      return;
    }
    try {
      const response = await fetch(`${BACKEND_URL}/translate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ glosses: sequence })
      });
      if (response.ok) {
        const data = await response.json();
        setTranslatedSentence(data.translation);
      }
    } catch (err) {
      console.error("Translation API error:", err);
    }
  };

  const startWebcam = async () => {
    setWebcamError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: TARGET_WIDTH, height: TARGET_HEIGHT, facingMode: "user" },
        audio: false
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        setWebcamActive(true);
        activeLoopRef.current = true;
      }
    } catch (err) {
      setWebcamError("Webcam block: Verify camera permissions.");
    }
  };

  const stopWebcam = () => {
    activeLoopRef.current = false;
    if (videoRef.current && videoRef.current.srcObject) {
      const tracks = videoRef.current.srcObject.getTracks();
      tracks.forEach(t => t.stop());
      videoRef.current.srcObject = null;
    }
    setWebcamActive(false);
    setPrediction("NO_HAND");
    setConfidence(0.0);
    clearCanvas(webcamCanvasRef.current);
  };

  const clearCanvas = (canvas) => {
    if (canvas) {
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
  };

  // Main Webcam frame capture loop
  useEffect(() => {
    if (!webcamActive) return;
    let timeoutId = null;

    const processFrame = async () => {
      if (!activeLoopRef.current) return;
      const video = videoRef.current;
      const canvas = webcamCanvasRef.current;
      const offscreen = offscreenCanvasRef.current;

      if (!video || !canvas || !offscreen || video.readyState < 2) {
        timeoutId = setTimeout(processFrame, PREDICT_INTERVAL_MS);
        return;
      }

      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }

      const ctx = offscreen.getContext("2d");
      offscreen.width = TARGET_WIDTH;
      offscreen.height = TARGET_HEIGHT;
      ctx.drawImage(video, 0, 0, TARGET_WIDTH, TARGET_HEIGHT);

      const base64Image = offscreen.toDataURL("image/jpeg", 0.85);

      try {
        const response = await fetch(`${BACKEND_URL}/predict`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: base64Image })
        });

        if (response.ok) {
          const data = await response.json();
          setPrediction(data.prediction);
          setConfidence(data.confidence);
          drawHandSkeleton(data.landmarks);

          // Record high-confidence signs to cumulative sequence
          if (data.prediction !== "NO_HAND" && data.prediction !== "UNKNOWN" && data.prediction !== "MODEL_NOT_TRAINED" && data.confidence > 0.82) {
            // Append to sentence sequence if different from last logged sign
            if (data.prediction !== lastLoggedSignRef.current) {
              lastLoggedSignRef.current = data.prediction;
              
              setGlossSequence(prev => {
                const updated = [...prev, data.prediction];
                // Trigger translation api asynchronously
                translateSequence(updated);
                return updated;
              });

              // Add to history list
              setPredictionHistory(prev => [
                { sign: data.prediction, confidence: data.confidence, time: new Date().toLocaleTimeString() },
                ...prev.slice(0, 14)
              ]);
            }
          } else if (data.prediction === "NO_HAND") {
            // Reset last logged sign when hand leaves screen, allowing user to sign same word again
            lastLoggedSignRef.current = "";
          }
        }
      } catch (err) {
        console.error("Frame upload failure:", err);
      }

      if (activeLoopRef.current) {
        timeoutId = setTimeout(processFrame, PREDICT_INTERVAL_MS);
      }
    };

    processFrame();
    return () => {
      if (timeoutId) clearTimeout(timeoutId);
    };
  }, [webcamActive]);

  const drawHandSkeleton = (landmarks) => {
    const canvas = webcamCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!landmarks || landmarks.length === 0) return;

    const w = canvas.width;
    const h = canvas.height;

    // Draw bones
    ctx.strokeStyle = "#38bdf8"; // Neon blue
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.shadowBlur = 6;
    ctx.shadowColor = "#38bdf8";

    for (const [start, end] of HAND_CONNECTIONS) {
      const p1 = landmarks[start];
      const p2 = landmarks[end];
      if (p1 && p2) {
        ctx.beginPath();
        ctx.moveTo(p1[0] * w, p1[1] * h);
        ctx.lineTo(p2[0] * w, p2[1] * h);
        ctx.stroke();
      }
    }

    // Draw joints
    ctx.shadowBlur = 0;
    landmarks.forEach((lm, idx) => {
      const isFingertip = [4, 8, 12, 16, 20].includes(idx);
      ctx.fillStyle = isFingertip ? "#ef4444" : "#22c55e"; // red tips, green joints
      ctx.beginPath();
      ctx.arc(lm[0] * w, lm[1] * h, isFingertip ? 5.5 : 4, 0, 2 * Math.PI);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1;
      ctx.stroke();
    });
  };

  const clearTranslation = () => {
    setGlossSequence([]);
    setTranslatedSentence("");
    lastLoggedSignRef.current = "";
  };

  const speakTranslation = () => {
    if (!translatedSentence) return;
    const utterance = new SpeechSynthesisUtterance(translatedSentence);
    utterance.rate = 0.9;
    window.speechSynthesis.cancel(); // clear previous
    window.speechSynthesis.speak(utterance);
  };

  const speakGloss = () => {
    if (!prediction || prediction === "NO_HAND" || prediction === "MODEL_NOT_TRAINED" || prediction === "UNKNOWN") return;
    const utterance = new SpeechSynthesisUtterance(prediction);
    utterance.rate = 0.9;
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(utterance);
  };

  return (
    <div className="min-h-screen bg-[#eff1f5] text-[#4c4f69] flex flex-col font-sans">
      
      {/* Header bar */}
      <header className="border-b border-[#ccd0da] bg-[#eff1f5]/80 backdrop-blur sticky top-0 z-50 px-6 py-4 flex items-center justify-between">
        <div className="flex items-center space-x-3">
          <div className="w-8 h-8 rounded-lg bg-indigo-600 flex items-center justify-center font-bold text-white shadow-lg shadow-indigo-600/30">
            🤟
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-tight text-[#4c4f69] flex items-center gap-2">
              SignGuard ASL Translation Platform
              <span className="text-xs bg-[#e6e9ef] text-[#1e66f5] border border-[#1e66f5]/20 px-2 py-0.5 rounded-full font-mono">
                v0.2
              </span>
            </h1>
            <p className="text-xs text-[#6c6f85]">Landmarks Smoothing & Natural Sentence Translator</p>
          </div>
        </div>

        <div className="flex items-center space-x-6">
          <button
            onClick={() => setDemoMode(!demoMode)}
            className={`px-4 py-1.5 rounded-full text-xs font-bold uppercase transition-colors shadow-sm ${demoMode ? 'bg-indigo-600 text-white shadow-indigo-600/30' : 'bg-white text-indigo-600 border-2 border-indigo-200 hover:bg-indigo-50'}`}
          >
            {demoMode ? "Exit Demo Mode" : "v0.3 Demo Mode"}
          </button>
          
          <div className="flex items-center space-x-2 bg-white/50 border border-[#ccd0da]/80 px-3.5 py-1.5 rounded-full text-xs">
            <span className={`w-2.5 h-2.5 rounded-full ${isApiOnline ? "bg-emerald-500 animate-pulse" : "bg-rose-500"}`}></span>
            <span className="text-[#4c4f69] font-medium">Backend: {isApiOnline ? "Online" : "Offline"}</span>
            {isApiOnline && (
              <span className={`ml-2 px-1.5 py-0.5 rounded text-[10px] uppercase font-bold ${modelLoaded ? "bg-[#e5f4e3] text-[#40a02b] border border-[#40a02b]/20" : "bg-[#f5e0e4] text-[#d20f39] border border-[#d20f39]/20"}`}>
                {modelLoaded ? "Model Ready" : "Untrained"}
              </span>
            )}
          </div>
        </div>
      </header>

      {/* Main Layout Grid or Demo Mode */}
      {demoMode ? (
        <main className="flex-1 max-w-7xl w-full mx-auto p-6">
          <DemoPanel />
        </main>
      ) : (
      <main className="flex-1 max-w-7xl w-full mx-auto p-6 grid grid-cols-1 lg:grid-cols-12 gap-6">
        
        {/* Left Section: Camera Monitor (7 Columns) */}
        <section className="lg:col-span-7 xl:col-span-8 flex flex-col space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-[#6c6f85]">Live Webcam Tracking</h2>
            {webcamActive && (
              <span className="text-xs text-[#40a02b] flex items-center space-x-1.5 font-mono">
                <span className="inline-block w-1.5 h-1.5 rounded-full bg-emerald-400 animate-ping"></span>
                <span>Smoothed Landmark stream active</span>
              </span>
            )}
          </div>

          <div className={`relative aspect-video rounded-2xl overflow-hidden glass-panel glass-panel-glow border-2 transition-all duration-300 ${webcamActive ? (prediction === "NO_HAND" ? "neon-border-indigo" : "neon-border-green") : "border-[#ccd0da]"} flex items-center justify-center bg-[#eff1f5]`}>
            {/* Live Video */}
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className={`absolute w-full h-full object-cover transition-opacity duration-300 ${webcamActive ? "opacity-100 scale-x-[-1]" : "opacity-0 pointer-events-none"}`}
            />

            {/* Tracking Skeleton Overlay Canvas */}
            <canvas
              ref={webcamCanvasRef}
              className={`absolute w-full h-full object-cover scale-x-[-1] z-10 pointer-events-none transition-opacity duration-300 ${webcamActive ? "opacity-100" : "opacity-0"}`}
            />

            {/* Hidden canvas */}
            <canvas ref={offscreenCanvasRef} className="hidden" />

            {/* Webcam cover */}
            {!webcamActive && (
              <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center z-20 space-y-4 bg-[#eff1f5]/80">
                <div className="w-14 h-14 rounded-full bg-[#e6e9ef] border border-[#1e66f5]/20 flex items-center justify-center text-[#1e66f5]">
                  <svg className="w-7 h-7" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.5" d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z"></path>
                  </svg>
                </div>
                <div>
                  <h3 className="text-sm font-semibold text-[#4c4f69]">Camera Connection Closed</h3>
                  <p className="text-xs text-[#6c6f85] max-w-xs mt-1">Activate your local camera feed to start the real-time ASL sign parser.</p>
                </div>
                <button
                  onClick={startWebcam}
                  disabled={!isApiOnline}
                  className={`px-5 py-2 rounded-xl font-medium text-xs shadow-lg transition-all duration-150 ${isApiOnline ? "bg-indigo-600 hover:bg-indigo-500 text-white shadow-indigo-600/25 hover:scale-[1.02]" : "bg-white text-[#5c5f77] cursor-not-allowed border border-[#ccd0da]"}`}
                >
                  Enable Camera
                </button>
              </div>
            )}

            {/* Webcam error */}
            {webcamError && (
              <div className="absolute bottom-4 left-4 right-4 bg-[#f5e0e4]/95 border border-rose-500/25 text-rose-300 text-xs px-3.5 py-2.5 rounded-xl flex items-center space-x-2 z-30">
                <span>⚠️ {webcamError}</span>
              </div>
            )}
          </div>

          {webcamActive && (
            <div className="flex justify-center">
              <button
                onClick={stopWebcam}
                className="px-5 py-2 bg-rose-600 hover:bg-rose-500 text-white rounded-xl text-xs font-semibold shadow-lg shadow-rose-950/20 transition-all duration-150 hover:scale-[1.02]"
              >
                Disable Camera
              </button>
            </div>
          )}

          {/* Classification Stats */}
          <div className="glass-panel rounded-2xl p-5 flex flex-col space-y-4">
            <div className="flex justify-between items-center">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-[#6c6f85]">Active Classifier Output</h2>
              <span className="text-[10px] text-[#4c4f69] font-medium bg-white px-2 py-1 rounded border border-[#ccd0da]">
                Direction: ASL ➔ English
              </span>
            </div>
            
            <div className="bg-[#eff1f5]/50 border border-[#ccd0da] rounded-xl p-5 flex flex-col items-center justify-center text-center h-32 relative overflow-hidden">
              <span className="text-[10px] uppercase font-bold text-[#6c6f85] absolute top-2.5">Current Gloss</span>
              
              {prediction === "NO_HAND" ? (
                <div className="flex flex-col items-center">
                  <span className="text-xl font-bold text-[#5c5f77]">NO HAND TRACKED</span>
                  <span className="text-[10px] text-[#6c6f85] mt-1">Place hand inside video boundaries</span>
                </div>
              ) : prediction === "MODEL_NOT_TRAINED" ? (
                <div className="text-center px-2">
                  <span className="text-sm font-bold text-[#d20f39]">MODEL UNTRAINED</span>
                  <span className="block text-[10px] text-[#6c6f85] mt-1">Collect samples and execute train.py</span>
                </div>
              ) : (
                <div className="flex flex-col items-center">
                  <div className="flex items-center">
                    <span className="text-3xl font-extrabold tracking-wide text-[#1e66f5] animate-pulse drop-shadow-[0_0_8px_rgba(99,102,241,0.2)]">
                      {prediction}
                    </span>
                    <button 
                      onClick={speakGloss}
                      title="Speak sign"
                      className="ml-3 p-1 bg-white hover:bg-[#e6e9ef] text-[#1e66f5] rounded-md border border-[#ccd0da] transition-colors flex items-center justify-center shrink-0 shadow-sm"
                    >
                      <span className="text-xs" aria-hidden="true">🔊</span>
                    </button>
                  </div>
                  <span className="mt-2 text-[9px] font-mono font-bold px-2 py-0.5 rounded bg-[#e5f4e3] text-[#40a02b] border border-[#40a02b]/20">
                    MATCH CONFIDENCE: {(confidence * 100).toFixed(0)}%
                  </span>
                </div>
              )}
            </div>

            {/* Confidence Slider Indicator */}
            {prediction !== "NO_HAND" && prediction !== "MODEL_NOT_TRAINED" && (
              <div className="space-y-1">
                <div className="w-full bg-white rounded-full h-1.5 overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-150 ${confidence > 0.85 ? "bg-emerald-500" : "bg-amber-500"}`}
                    style={{ width: `${confidence * 100}%` }}
                  />
                </div>
              </div>
            )}
          </div>

          {/* Natural Sentence Translator Panel (Full translation sequence output) */}
          <div className="glass-panel rounded-2xl p-5 flex flex-col space-y-3.5">
            <div className="flex justify-between items-center">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[#6c6f85]">Sentence Translator</h3>
              {glossSequence.length > 0 && (
                <button
                  onClick={clearTranslation}
                  className="text-xs text-[#1e66f5] hover:text-[#1e66f5] transition"
                >
                  Clear Sequence
                </button>
              )}
            </div>
            
            <div className="bg-white/60 border border-[#ccd0da] rounded-xl p-4.5 min-h-[90px] flex flex-col justify-between">
              {glossSequence.length === 0 ? (
                <span className="text-xs text-[#6c6f85] italic">No sentence generated yet. Perform signs in front of the camera to begin translating a continuous sequence.</span>
              ) : (
                <div className="space-y-3">
                  <div className="flex justify-between items-start">
                    <div className="text-base font-bold text-[#4c4f69] tracking-wide border-l-2 border-indigo-500 pl-3 flex-1">
                      {translatedSentence || "Translating..."}
                    </div>
                    {translatedSentence && (
                      <button 
                        onClick={speakTranslation}
                        title="Speak translation"
                        className="ml-3 p-1.5 bg-[#eff1f5] hover:bg-[#e6e9ef] text-[#1e66f5] rounded-lg border border-[#ccd0da] transition-colors flex items-center justify-center shrink-0 shadow-sm"
                      >
                        <span className="text-sm" aria-hidden="true">🔊</span>
                      </button>
                    )}
                  </div>
                  
                  {/* Gloss sequence pill badges */}
                  <div className="flex flex-wrap gap-1.5 pt-1.5 border-t border-[#ccd0da]/40">
                    <span className="text-[10px] text-[#6c6f85] font-mono font-bold flex items-center mr-1">GLOSS SEQUENCE:</span>
                    {glossSequence.map((gloss, idx) => (
                      <span key={idx} className="bg-[#e6e9ef] text-[#1e66f5] border border-[#1e66f5]/20 px-2 py-0.5 rounded text-[10px] font-mono">
                        {gloss}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </section>

        {/* Right Section: Sign Guides & Predictions (5 Columns) */}
        <section className="lg:col-span-5 flex flex-col space-y-6">
          
          {/* Interactive Sign Guide (Demonstrates signs using mathematical coordinate trajectory playback) */}
          <div className="glass-panel rounded-2xl p-5 flex flex-col space-y-4">
            <div className="flex justify-between items-center">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-[#6c6f85]">Virtual Sign Guide</h2>
              <div className="flex items-center space-x-2">
                <span className="text-[10px] text-[#4c4f69] font-medium bg-white px-2 py-1 rounded border border-[#ccd0da]">
                  Direction: English ➔ {selectedLang}
                </span>
                <span className="text-[10px] bg-[#f9e2af] text-[#df8e1d] border border-[#df8e1d]/25 px-2 py-0.5 rounded font-mono">
                  Guide Active
                </span>
              </div>
            </div>

            {/* Controls for Text-to-Sign */}
            <div className="flex items-center space-x-3 mb-1">
              <select 
                value={selectedLang}
                onChange={(e) => setSelectedLang(e.target.value)}
                className="bg-white border border-[#ccd0da] text-[#4c4f69] text-xs rounded-lg px-2 py-1.5 focus:outline-none focus:border-[#1e66f5]"
              >
                <option value="ASL">ASL</option>
                <option value="ISL">ISL</option>
                <option value="BSL">BSL</option>
              </select>
              
              <form onSubmit={handleTextToSignSubmit} className="flex-1 flex">
                <input 
                  type="text" 
                  value={textInput}
                  onChange={(e) => setTextInput(e.target.value)}
                  placeholder="Type english to translate..."
                  className="w-full bg-white border border-[#ccd0da] text-[#4c4f69] text-xs rounded-l-lg px-3 py-1.5 focus:outline-none focus:border-[#1e66f5]"
                />
                <button type="submit" disabled={!isApiOnline} className="bg-[#1e66f5] hover:bg-indigo-500 text-white text-xs px-3 py-1.5 rounded-r-lg transition">
                  Translate
                </button>
              </form>
            </div>

            {/* Sign selection pills */}
            <div className="flex flex-wrap gap-1.5">
              {SUPPORTED_SIGNS.map((sign) => (
                <button
                  key={sign}
                  onClick={() => setSelectedGuideSign(sign)}
                  className={`px-3 py-1 rounded-lg text-xs font-semibold transition ${selectedGuideSign === sign ? "bg-[#df8e1d] text-white font-bold" : "bg-white/80 hover:bg-[#e6e9ef] text-[#4c4f69] border border-[#ccd0da]"}`}
                >
                  {sign}
                </button>
              ))}
            </div>

            <div className="relative rounded-xl overflow-hidden border border-[#ccd0da] bg-[#eff1f5] flex items-center justify-center min-h-[210px] w-full">
              {avatarLoading && (
                <div className="absolute inset-0 bg-[#eff1f5]/85 flex items-center justify-center text-xs text-[#6c6f85] animate-pulse z-10 pointer-events-none">
                  Fetching guides...
                </div>
              )}
              <ThreeAvatar frames={avatarFrames} selectedGuideSign={selectedGuideSign} />
              
              <div className="absolute bottom-2 left-3 text-[10px] font-mono text-[#6c6f85] pointer-events-none">
                Demonstrating: <span className="text-[#df8e1d] font-bold">{selectedGuideSign}</span>
              </div>
            </div>
          </div>

          {/* Translation Log History */}
          <div className="glass-panel rounded-2xl p-5 flex flex-col min-h-[200px] max-h-[280px]">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-[#6c6f85] mb-3">Translation Feed</h2>
            
            {predictionHistory.length === 0 ? (
              <div className="flex-1 flex flex-col items-center justify-center text-center text-slate-650 p-4 border border-dashed border-[#ccd0da] rounded-xl">
                <span className="text-xs text-[#5c5f77]">Feed empty. Valid sign detections appear here.</span>
              </div>
            ) : (
              <div className="flex-1 overflow-y-auto space-y-2 pr-1">
                {predictionHistory.map((item, idx) => (
                  <div key={idx} className="flex justify-between items-center bg-white/30 hover:bg-white/60 border border-[#ccd0da]/50 px-3 py-2 rounded-xl transition duration-100">
                    <div className="flex items-center space-x-2">
                      <span className="text-[10px] font-mono font-bold text-[#6c6f85]">
                        {predictionHistory.length - idx}.
                      </span>
                      <span className="text-xs font-semibold text-[#4c4f69]">{item.sign}</span>
                    </div>
                    <div className="flex items-center space-x-3 text-right">
                      <span className="text-[9px] font-mono text-[#5c5f77]">{item.time}</span>
                      <span className="text-[10px] font-mono font-bold text-emerald-500">{(item.confidence * 100).toFixed(0)}%</span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>
      </main>
      )}

      {/* Footer System Logs */}
      <footer className="mt-auto border-t border-[#ccd0da] bg-[#eff1f5] p-5 flex flex-col md:flex-row items-center justify-between space-y-3 md:space-y-0 text-[#6c6f85] text-xs">
        <div className="flex flex-col space-y-1">
          <p className="font-semibold text-[#6c6f85]">System Log Channel:</p>
          <p className={`${isApiOnline ? "text-[#1e66f5]" : "text-[#d20f39]"}`}>{statusMessage}</p>
          {isApiOnline && modelLoaded && <p className="text-[10px] font-mono text-[#5c5f77]">Model File: {modelPath}</p>}
        </div>
        
        <div className="flex items-center space-x-2">
          <span className="text-[9px] uppercase font-bold text-[#5c5f77]">Architecture v0.2</span>
        </div>
      </footer>
    </div>
  );
}

export default App;
