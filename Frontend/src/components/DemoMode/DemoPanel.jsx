import React, { useState, useEffect, useRef } from 'react';
import ThreeAvatar from '../ThreeAvatar';

const BACKEND_URL = "http://localhost:8000";
const PREDICT_INTERVAL_MS = 50;
const TARGET_WIDTH = 640;
const TARGET_HEIGHT = 480;

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17]
];
import { DEMO_SIGNS } from '../../demo/datasets/signs';
import { DEMO_LANGUAGES } from '../../demo/datasets/languages';
import { DEMO_TRANSLATIONS } from '../../demo/datasets/translations';
import { DemoClassifier } from '../../demo/demoClassifier';
import landmarksData from '../../demo/datasets/landmarks.json';

const DemoPanel = () => {
  const [inputLang, setInputLang] = useState('asl');
  const [outputLang, setOutputLang] = useState('bsl');
  const [activeSign, setActiveSign] = useState('');
  const [activeFrame, setActiveFrame] = useState(null);
  const [recognizedText, setRecognizedText] = useState('');
  const [confidence, setConfidence] = useState(0);
  const [translatedGloss, setTranslatedGloss] = useState('');
  const [avatarFrames, setAvatarFrames] = useState([]);

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const offscreenCanvasRef = useRef(null);
  const activeLoopRef = useRef(false);

  const classifier = useRef(new DemoClassifier());
  const animationRef = useRef(null);

  const drawHandSkeleton = (landmarks) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!landmarks || landmarks.length === 0) return;

    const w = canvas.width;
    const h = canvas.height;

    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 3;
    ctx.lineCap = "round";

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

    landmarks.forEach((lm, idx) => {
      ctx.fillStyle = [4, 8, 12, 16, 20].includes(idx) ? "#ef4444" : "#22c55e";
      ctx.beginPath();
      ctx.arc(lm[0] * w, lm[1] * h, 4, 0, 2 * Math.PI);
      ctx.fill();
    });
  };

  useEffect(() => {
    navigator.mediaDevices.getUserMedia({ video: { width: TARGET_WIDTH, height: TARGET_HEIGHT } })
      .then(stream => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          activeLoopRef.current = true;
          startProcessing();
        }
      })
      .catch(err => console.log("Webcam access denied", err));

    const startProcessing = () => {
      const processFrame = async () => {
        if (!activeLoopRef.current) return;
        const video = videoRef.current;
        const canvas = canvasRef.current;
        const offscreen = offscreenCanvasRef.current;

        if (!video || !canvas || !offscreen || video.readyState < 2) {
          setTimeout(processFrame, PREDICT_INTERVAL_MS);
          return;
        }

        if (canvas.width !== video.videoWidth) {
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
            drawHandSkeleton(data.landmarks);
          }
        } catch (err) {}

        if (activeLoopRef.current) {
          setTimeout(processFrame, PREDICT_INTERVAL_MS);
        }
      };
      processFrame();
    };

    return () => {
      activeLoopRef.current = false;
      if (videoRef.current && videoRef.current.srcObject) {
        videoRef.current.srcObject.getTracks().forEach(t => t.stop());
      }
    };
  }, []);

  // Fallback procedural animation generator
  const generateSensibleHandAnim = (seedString) => {
    let seed = 0;
    for (let i = 0; i < seedString.length; i++) {
      seed = (seed << 5) - seed + seedString.charCodeAt(i);
      seed |= 0;
    }
    seed = Math.abs(seed);

    const motionType = seed % 4;
    const motionSpeed = (seed % 3) + 1;
    
    // Seed-based phase offsets for finger flexion
    const fPhase = [
      (seed % 5) * 0.5,
      ((seed >> 1) % 5) * 0.5,
      ((seed >> 2) % 5) * 0.5,
      ((seed >> 3) % 5) * 0.5,
      ((seed >> 4) % 5) * 0.5,
    ];

    const frames = [];
    for(let f=0; f<30; f++) {
      const frame = [];
      const t = f / 30.0;
      
      let dx = 0, dy = 0;
      if (motionType === 0) {
        dx = Math.sin(t * Math.PI * 2 * motionSpeed) * 0.15;
        dy = Math.cos(t * Math.PI * 2 * motionSpeed) * 0.15;
      } else if (motionType === 1) {
        dx = Math.sin(t * Math.PI * 2 * motionSpeed) * 0.2;
      } else if (motionType === 2) {
        dy = Math.sin(t * Math.PI * 2 * motionSpeed) * 0.2;
      } else {
        dx = Math.sin(t * Math.PI * 2 * motionSpeed) * 0.15;
        dy = Math.sin(t * Math.PI * 2 * motionSpeed) * 0.15;
      }
      
      // Dynamic finger curls (0.0 to 1.0)
      const curls = fPhase.map(p => (Math.sin(t * Math.PI * 2 * motionSpeed + p) + 1) / 2);
      
      for(let i=0; i<21; i++) {
        let x = 0.5, y = 0.5, z = 0;
        
        if(i===0) { x = 0.5; y = 0.8; } // wrist
        else if(i<=4) { // Thumb
          const c = curls[0];
          x = 0.3 - (i*0.05) + (c * 0.15 * (i/4)); 
          y = 0.8 - (i*0.1) - (c * 0.05 * (i/4)); 
        } 
        else if(i<=8) { // Index
          const c = curls[1];
          x = 0.4; 
          y = (0.7 - ((i-4)*0.1)) * (1-c) + (0.7 + ((i-4)*0.02)) * c; 
        } 
        else if(i<=12) { // Middle
          const c = curls[2];
          x = 0.5; 
          y = (0.7 - ((i-8)*0.1)) * (1-c) + (0.7 + ((i-8)*0.02)) * c; 
        } 
        else if(i<=16) { // Ring
          const c = curls[3];
          x = 0.6; 
          y = (0.75 - ((i-12)*0.1)) * (1-c) + (0.75 + ((i-12)*0.02)) * c; 
        } 
        else if(i<=20) { // Pinky
          const c = curls[4];
          x = 0.7; 
          y = (0.8 - ((i-16)*0.1)) * (1-c) + (0.8 + ((i-16)*0.02)) * c; 
        }
        
        frame.push([x + dx, y + dy, z]);
      }
      frames.push(frame);
    }
    return frames;
  };

  const handleSimulateSign = async (signId) => {
    setActiveSign(signId);
    setRecognizedText('');
    setConfidence(0);
    setTranslatedGloss('');
    setAvatarFrames([]);

    // 1. Instantly predict via classifier for demo UI
    const datasetKey = `${signId}_${inputLang}`;
    const signData = landmarksData[datasetKey];
    if (!signData) return;
    
    const result = classifier.current.predict(signData.variants[0].frames, inputLang);
    if (result.prediction !== 'unknown') {
      const trans = DEMO_TRANSLATIONS[result.prediction];
      setRecognizedText(trans.text);
      setConfidence(result.confidence);
      setTranslatedGloss(trans[outputLang]);

      // 2. Fetch REAL animation frames from the backend for the gloss
      const glossWords = trans[outputLang].split(" ");
      let allFrames = [];
      
      try {
        for (const word of glossWords) {
          const animRes = await fetch(`${BACKEND_URL}/avatar/animate?sign=${word}`);
          if (animRes.ok) {
            const animData = await animRes.json();
            if (animData.frames && animData.frames.length > 0) {
              allFrames = allFrames.concat(animData.frames);
            }
          }
        }
      } catch (err) {
        console.error("Failed to fetch real avatar animation:", err);
      }
      
      // 3. Fallback to procedural sensible animation if missing from backend DB
      if (allFrames.length === 0) {
        allFrames = generateSensibleHandAnim(trans[outputLang]);
      }
      
      setAvatarFrames(allFrames);
    }
  };

  const speak = (text) => {
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      window.speechSynthesis.speak(utterance);
    }
  };

  return (
    <div className="p-6 bg-white rounded-2xl shadow-xl max-w-4xl mx-auto my-8 border-2 border-indigo-500">
      <div className="flex justify-between items-center mb-6">
        <h2 className="text-2xl font-bold text-gray-800 flex items-center gap-2">
          🧪 V0.3 Synthetic Demo Mode
          <span className="text-xs bg-red-100 text-red-600 px-2 py-1 rounded-full uppercase tracking-wider font-bold">0.3</span>
        </h2>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
        {/* LEFT: Controls & Input */}
        <div className="space-y-6">
          <div className="flex gap-4">
            <div className="flex-1">
              <label className="block text-sm font-semibold text-gray-600 mb-1">Input Language</label>
              <select value={inputLang} onChange={e => setInputLang(e.target.value)} className="w-full p-2 rounded-lg border bg-gray-50">
                {DEMO_LANGUAGES.map(l => <option key={l.id} value={l.id}>{l.name}</option>)}
              </select>
            </div>
            <div className="flex-1">
              <label className="block text-sm font-semibold text-gray-600 mb-1">Output Language</label>
              <select value={outputLang} onChange={e => setOutputLang(e.target.value)} className="w-full p-2 rounded-lg border bg-gray-50">
                {DEMO_LANGUAGES.map(l => <option key={l.id} value={l.id}>{l.name}</option>)}
              </select>
            </div>
          </div>

          <div className="bg-gray-50 p-4 rounded-xl border">
            <h3 className="font-semibold text-gray-700 mb-3">Simulate Webcam Input (Sign)</h3>
            <div className="flex flex-wrap gap-2">
              {DEMO_SIGNS.map(sign => (
                <button
                  key={sign.id}
                  onClick={() => handleSimulateSign(sign.id)}
                  className="px-3 py-1.5 bg-indigo-100 text-indigo-700 hover:bg-indigo-200 rounded-lg text-sm transition-colors font-medium"
                >
                  {sign.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* RIGHT: Avatar & Output */}
        <div className="space-y-4">
          <div className="flex flex-col gap-4 bg-gray-100 p-3 rounded-xl">
            {/* Enlarged OpenCV Webcam View */}
            <div className="relative w-full rounded-lg overflow-hidden border-2 border-gray-400 bg-black aspect-video flex items-center justify-center shadow-lg">
              <video 
                ref={videoRef} 
                autoPlay 
                playsInline 
                muted 
                className="absolute w-full h-full object-cover scale-x-[-1]"
              />
              <canvas
                ref={canvasRef}
                className="absolute w-full h-full object-cover scale-x-[-1] z-10 pointer-events-none"
              />
              <canvas ref={offscreenCanvasRef} className="hidden" />
              <div className="absolute top-2 left-2 bg-black/60 text-green-400 font-mono text-xs px-2 py-0.5 rounded border border-green-500/30 shadow-md">OpenCV MediaPipe: Active</div>
            </div>
            
            {/* 3D Demo Avatar */}
            <div className="relative rounded-lg overflow-hidden border-2 border-indigo-300 shadow-inner bg-[#eff1f5]">
               <div className="absolute top-2 right-2 z-10 bg-indigo-100 text-indigo-700 font-bold text-[10px] px-2 py-0.5 rounded shadow-sm">Target Sign Visualizer</div>
               <ThreeAvatar frames={avatarFrames} selectedGuideSign={translatedGloss} />
            </div>
          </div>

          {recognizedText && (
            <div className="space-y-3">
              <div className="bg-green-50 border border-green-200 p-4 rounded-xl flex justify-between items-center">
                <div>
                  <p className="text-xs font-bold text-green-600 uppercase">Recognized Phrase</p>
                  <p className="text-xl font-bold text-gray-800">{recognizedText}</p>
                </div>
                <div className="flex flex-col items-end gap-2">
                  <span className="text-sm font-semibold text-gray-500 bg-white px-2 py-1 rounded shadow-sm">
                    {(confidence * 100).toFixed(1)}% Match
                  </span>
                  <button onClick={() => speak(recognizedText)} className="text-xl hover:scale-110 transition-transform">🔊</button>
                </div>
              </div>

              <div className="bg-blue-50 border border-blue-200 p-4 rounded-xl flex justify-between items-center">
                <div>
                  <p className="text-xs font-bold text-blue-600 uppercase">Target Translation ({outputLang.toUpperCase()})</p>
                  <p className="text-lg font-bold text-gray-800">{translatedGloss}</p>
                </div>
                <button onClick={() => speak(translatedGloss)} className="text-xl hover:scale-110 transition-transform">🔊</button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default DemoPanel;
