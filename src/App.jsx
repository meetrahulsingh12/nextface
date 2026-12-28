import { useEffect, useRef, useState } from "react";
import * as ort from "onnxruntime-web";
import "./App.css";

// Load ONNX Runtime WASM files reliably in Vite
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/";

// Alphabetical order matching PyTorch ImageFolder for the 4 mood classes
const MOOD_CLASSES = ["angry", "happy", "neutral", "sad"];

function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const moodSessionRef = useRef(null);
  const ageGenderSessionRef = useRef(null);
  const ageHistoryRef = useRef([]);
  const genderHistoryRef = useRef([]);
  const lastSpokenRef = useRef({ text: "", time: 0 });
  const runningRef = useRef(false);

  const [status, setStatus] = useState("INITIALIZING NEURAL CORES...");
  const [mood, setMood] = useState("Neutral");
  const [gender, setGender] = useState("--");
  const [estimatedAge, setEstimatedAge] = useState("--");
  const [confidence, setConfidence] = useState(0);
  const [scores, setScores] = useState({ angry: 0, happy: 0, neutral: 0, sad: 0 });
  const [voiceOn, setVoiceOn] = useState(true);
  const [running, setRunning] = useState(false);

  // Text-to-speech announcement with a 3-second cooldown
  const speak = (text) => {
    if (!voiceOn || !("speechSynthesis" in window)) return;
    const now = Date.now();
    if (lastSpokenRef.current.text === text && now - lastSpokenRef.current.time < 3000) {
      return;
    }
    window.speechSynthesis.cancel();
    const msg = new SpeechSynthesisUtterance(text);
    msg.rate = 1.05;
    window.speechSynthesis.speak(msg);
    lastSpokenRef.current = { text, time: now };
  };

  // Load both ONNX models independently so one failure does not block the other
  useEffect(() => {
    const loadModels = async () => {
      const errors = [];

      try {
        moodSessionRef.current = await ort.InferenceSession.create("/nextface_mood.onnx", {
          executionProviders: ["wasm"],
        });
      } catch (err) {
        console.error("Mood model error:", err);
        errors.push(`Mood core: ${err.message}`);
      }

      try {
        ageGenderSessionRef.current = await ort.InferenceSession.create("/nextface_age_gender.onnx", {
          executionProviders: ["wasm"],
        });
      } catch (err) {
        console.error("Age/Gender model error:", err);
        errors.push(`Bio core: ${err.message}`);
      }

      if (errors.length === 0) {
        setStatus("NEURAL ENGINE ONLINE // READY TO SCAN");
      } else {
        setStatus("SYSTEM ALERT -> " + errors.join(" | "));
      }
    };

    loadModels();
  }, []);

  // Initialize webcam stream
  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: 480, height: 480 },
      });
      videoRef.current.srcObject = stream;
      videoRef.current.onloadeddata = () => {
        runningRef.current = true;
        setRunning(true);
        setStatus("BIOMETRIC SCAN ACTIVE // LIVE TELEMETRY");
        runPredictionLoop();
      };
    } catch (err) {
      setStatus("OPTICAL SENSOR ACCESS DENIED");
    }
  };

  // Stop webcam stream cleanly
  const stopCamera = () => {
    runningRef.current = false;
    setRunning(false);
    if (videoRef.current && videoRef.current.srcObject) {
      videoRef.current.srcObject.getTracks().forEach((track) => track.stop());
      videoRef.current.srcObject = null;
    }
    ageHistoryRef.current = [];
    genderHistoryRef.current = [];
    setStatus("OPTICAL SENSOR STANDBY // CLICK ACTIVATE");
  };

  // Crop central face region (56%) and run Mood + Age/Gender ONNX models
  const runPredictionLoop = async () => {
    if (!runningRef.current) return;

    const video = videoRef.current;
    const canvas = canvasRef.current;
    const moodSession = moodSessionRef.current;
    const ageGenderSession = ageGenderSessionRef.current;

    if (!video || !canvas || (!moodSession && !ageGenderSession)) {
      setTimeout(() => requestAnimationFrame(runPredictionLoop), 250);
      return;
    }

    try {
      const ctx = canvas.getContext("2d");
      const vw = video.videoWidth || 480;
      const vh = video.videoHeight || 480;

      // Crop the face region (56% of frame) matching the HUD scanner reticle
      const cropSize = Math.min(vw, vh) * 0.56;
      const sx = (vw - cropSize) / 2;
      const sy = (vh - cropSize) * 0.42;

      // Mirror horizontally and resize cropped face to 128x128
      ctx.save();
      ctx.scale(-1, 1);
      ctx.drawImage(video, sx, sy, cropSize, cropSize, -128, 0, 128, 128);
      ctx.restore();

      const imgData = ctx.getImageData(0, 0, 128, 128).data;
      const floatData = new Float32Array(3 * 128 * 128);

      // ImageNet normalization matching MobileNetV2 preprocessing
      for (let i = 0; i < 128 * 128; i++) {
        floatData[i] = (imgData[i * 4] / 255.0 - 0.485) / 0.229;                 // Red
        floatData[128 * 128 + i] = (imgData[i * 4 + 1] / 255.0 - 0.456) / 0.224; // Green
        floatData[2 * 128 * 128 + i] = (imgData[i * 4 + 2] / 255.0 - 0.406) / 0.225; // Blue
      }

      const inputTensor = new ort.Tensor("float32", floatData, [1, 3, 128, 128]);

      // Run Mood inference if loaded
      if (moodSession) {
        const moodResults = await moodSession.run({ [moodSession.inputNames[0]]: inputTensor });
        const logits = moodResults[moodSession.outputNames[0]].data;

        const expScores = Array.from(logits).map((x) => Math.exp(x));
        const sumExp = expScores.reduce((a, b) => a + b, 0);
        const probs = expScores.map((x) => x / sumExp);

        const newScores = {};
        let maxIdx = 0;
        for (let i = 0; i < MOOD_CLASSES.length; i++) {
          newScores[MOOD_CLASSES[i]] = Math.round(probs[i] * 100);
          if (probs[i] > probs[maxIdx]) maxIdx = i;
        }
        setScores(newScores);

        const detected = MOOD_CLASSES[maxIdx];
        const confPercent = newScores[detected];
        setConfidence(confPercent);

        const formattedMood = detected.charAt(0).toUpperCase() + detected.slice(1);
        setMood(formattedMood);

        if (detected !== "neutral" && confPercent > 50) {
          speak(`You look ${detected}`);
        }
      }

      // Run Age + Gender inference if loaded
      if (ageGenderSession) {
        const agResults = await ageGenderSession.run({
          [ageGenderSession.inputNames[0]]: inputTensor,
        });
        const agData = agResults[ageGenderSession.outputNames[0]].data;
        const rawAge = agData[0] * 100;
        const femaleProb = 1 / (1 + Math.exp(-agData[1]));

        ageHistoryRef.current.push(rawAge);
        genderHistoryRef.current.push(femaleProb);
        if (ageHistoryRef.current.length > 10) {
          ageHistoryRef.current.shift();
          genderHistoryRef.current.shift();
        }

        const avgAge = Math.round(
          ageHistoryRef.current.reduce((a, b) => a + b, 0) / ageHistoryRef.current.length
        );
        const avgFemaleProb =
          genderHistoryRef.current.reduce((a, b) => a + b, 0) / genderHistoryRef.current.length;

        setEstimatedAge(`~${avgAge} YRS`);
        setGender(avgFemaleProb >= 0.5 ? "FEMALE" : "MALE");
      }
    } catch (err) {
      console.error("Inference error:", err);
      setStatus("INFERENCE FAULT: " + err.message);
      return;
    }

    if (runningRef.current) {
      setTimeout(() => requestAnimationFrame(runPredictionLoop), 150);
    }
  };

  return (
    <div className="app-shell">
      <div className="cyber-grid-bg" />

      <div className="app-container">
        <header className="header">
          <div className="brand-row">
            <span className="pulse-dot" />
            <h1>
              NEXT<span>FACE</span>
            </h1>
            <span className="version-tag">v1.0 // CNN HUD</span>
          </div>
          <p className="subtitle">NEURAL BIOMETRIC EMOTION, GENDER & AGE ANALYZER</p>
          <div className="badge">{status}</div>
        </header>

        <div className="controls">
          {!running ? (
            <button className="btn primary" onClick={startCamera}>
              ACTIVATE SCANNER
            </button>
          ) : (
            <button className="btn danger" onClick={stopCamera}>
              TERMINATE SCAN
            </button>
          )}
          <button
            className={`btn secondary ${voiceOn ? "voice-active" : ""}`}
            onClick={() => setVoiceOn(!voiceOn)}
          >
            VOICE SYNTH: {voiceOn ? "ONLINE" : "MUTED"}
          </button>
        </div>

        {/* Two-column futuristic HUD layout */}
        <div className="main-layout">
          <div className="left-panel">
            <div className="camera-frame">
              <span className="hud-corner tl" />
              <span className="hud-corner tr" />
              <span className="hud-corner bl" />
              <span className="hud-corner br" />

              <div className="camera-box">
                <video ref={videoRef} autoPlay playsInline muted className="video-feed" />
                {running && (
                  <>
                    <div className="face-guide" />
                    <div className="scan-line" />
                    <div className="hud-overlay-label">TARGET LOCK // 128x128 RGB</div>
                  </>
                )}
                {!running && (
                  <div className="camera-placeholder">
                    <span>OPTICAL FEED OFFLINE</span>
                  </div>
                )}
                <canvas ref={canvasRef} width="128" height="128" className="hidden-canvas" />
              </div>
            </div>
          </div>

          <div className="right-panel">
            <div className="stats-grid">
              <div className="stat-card">
                <span className="stat-label">DETECTED MOOD</span>
                <h2 className="stat-value neon-cyan">{mood}</h2>
              </div>
              <div className="stat-card">
                <span className="stat-label">BIOMETRIC GENDER</span>
                <h2 className="stat-value neon-violet">{gender}</h2>
              </div>
              <div className="stat-card">
                <span className="stat-label">ESTIMATED AGE</span>
                <h2 className="stat-value neon-emerald">{estimatedAge}</h2>
              </div>
              <div className="stat-card">
                <span className="stat-label">NEURAL CONFIDENCE</span>
                <h2 className="stat-value neon-amber">{confidence}%</h2>
              </div>
            </div>

            <div className="prob-card">
              <div className="prob-header">
                <span className="stat-label">EMOTION PROBABILITY MATRIX</span>
                <span className="matrix-tag">SOFTMAX TELEMETRY</span>
              </div>
              <div className="prob-grid">
                {MOOD_CLASSES.map((m) => (
                  <div
                    key={m}
                    className={`prob-item ${mood.toLowerCase() === m ? "active" : ""}`}
                  >
                    <div className="prob-name">{m}</div>
                    <div className="prob-score">{scores[m]}%</div>
                    <div className="prob-bar-bg">
                      <div
                        className="prob-bar-fill"
                        style={{ width: `${scores[m]}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;