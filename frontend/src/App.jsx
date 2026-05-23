import React, { useState, useRef, useEffect } from 'react';
import { Mic, Upload, Play, Pause, Brain, Activity, Volume2, AlertCircle, CheckCircle, Loader, User, X } from 'lucide-react';

const API_URL = 'http://localhost:5000/api';

// --- NEW HELPER COMPONENT: FAKE WAVEFORM ---
const Waveform = ({ isPlaying }) => {
  return (
    <div className="flex items-center justify-center gap-1 h-12 mb-4">
      {[...Array(20)].map((_, i) => (
        <div
          key={i}
          className={`w-1.5 rounded-full transition-all duration-150 ${
            isPlaying ? 'bg-pink-400 animate-pulse' : 'bg-white/10'
          }`}
          style={{
            height: isPlaying ? `${Math.max(20, Math.random() * 100)}%` : '20%',
            animationDelay: `${i * 0.05}s`
          }}
        />
      ))}
    </div>
  );
};

const SpeechEmotionDetection = () => {
  const [activeTab, setActiveTab] = useState('record');
  const [isRecording, setIsRecording] = useState(false);
  const [audioBlob, setAudioBlob] = useState(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [prediction, setPrediction] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [audioUrl, setAudioUrl] = useState(null);
  const [error, setError] = useState(null);
  const [success, setSuccess] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [recordingTime, setRecordingTime] = useState(0);
  
  const [isDragging, setIsDragging] = useState(false);
  const [analysisSource, setAnalysisSource] = useState(null); 
  
  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const audioRef = useRef(null);
  const fileInputRef = useRef(null);
  const timerRef = useRef(null);
  const streamRef = useRef(null);

  // ... (Keep existing useEffects for metrics and timer) ...
  useEffect(() => {
    fetch(`${API_URL}/metrics`)
      .then(res => res.json())
      .then(data => setMetrics(data))
      .catch(err => console.error('Failed to load metrics:', err));
  }, []);

  useEffect(() => {
    if (isRecording) {
      timerRef.current = setInterval(() => {
        setRecordingTime(prev => prev + 1);
      }, 1000);
    } else {
      setRecordingTime(0);
      if (timerRef.current) clearInterval(timerRef.current);
    }
    return () => { if (timerRef.current) clearInterval(timerRef.current); };
  }, [isRecording]);

  const formatTime = (seconds) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins}:${secs.toString().padStart(2, '0')}`;
  };

  // ... (Keep existing startRecording, stopRecording, processFile functions) ...
  const startRecording = async () => {
    try {
      setError(null);
      setSuccess(null);
      setAnalysisSource('record'); 
      
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, sampleRate: 22050, echoCancellation: true, noiseSuppression: true, autoGainControl: true }
      });
      
      streamRef.current = stream;
      const mimeTypes = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4', 'audio/wav'];
      let selectedMimeType = mimeTypes.find(type => MediaRecorder.isTypeSupported(type));
      if (!selectedMimeType) throw new Error('No supported audio format found');
      
      mediaRecorderRef.current = new MediaRecorder(stream, { mimeType: selectedMimeType });
      audioChunksRef.current = [];

      mediaRecorderRef.current.ondataavailable = (event) => {
        if (event.data.size > 0) audioChunksRef.current.push(event.data);
      };

      mediaRecorderRef.current.onstop = () => {
        const blob = new Blob(audioChunksRef.current, { type: selectedMimeType });
        setAudioBlob(blob);
        setAudioUrl(URL.createObjectURL(blob));
        if (streamRef.current) {
          streamRef.current.getTracks().forEach(track => track.stop());
          streamRef.current = null;
        }
        setSuccess('Recording captured successfully!');
      };

      mediaRecorderRef.current.start(100);
      setIsRecording(true);
      setSuccess('Recording started...');
    } catch (error) {
      console.error('Recording error:', error);
      setError(`Microphone access denied: ${error.message}`);
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
    }
  };

  const processFile = (file) => {
    if (file) {
      setAudioBlob(file);
      setAudioUrl(URL.createObjectURL(file));
      setAnalysisSource('upload');
      setError(null);
      setSuccess(`File "${file.name}" loaded successfully!`);
      setPrediction(null);
    }
  };

  const handleFileUpload = (event) => {
    const file = event.target.files[0];
    processFile(file);
  };

  const handleDragOver = (e) => { e.preventDefault(); setIsDragging(true); };
  const handleDragLeave = (e) => { e.preventDefault(); setIsDragging(false); };
  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('audio/')) { processFile(file); } 
    else { setError('Please drop a valid audio file.'); }
  };

  const clearAudio = () => {
    setAudioBlob(null);
    setAudioUrl(null);
    setPrediction(null);
    setSuccess(null);
    setError(null);
    setIsPlaying(false); // Stop playing if cleared
  };

  // ... (Keep existing togglePlayback and detectEmotion) ...
  const togglePlayback = () => {
    if (audioRef.current) {
      if (isPlaying) {
        audioRef.current.pause();
      } else {
        audioRef.current.play().catch(e => setError('Failed to play audio'));
      }
      setIsPlaying(!isPlaying);
    }
  };

  const detectEmotion = async () => {
    if (!audioBlob) { setError('No audio to analyze'); return; }
    setIsProcessing(true);
    setPrediction(null);
    setError(null);

    try {
      const formData = new FormData();
      let ext = 'wav';
      if (audioBlob.type.includes('webm')) ext = 'webm';
      else if (audioBlob.type.includes('mp4')) ext = 'mp4';
      
      const file = new File([audioBlob], `audio.${ext}`, { type: audioBlob.type });
      formData.append('audio', file);

      const response = await fetch(`${API_URL}/predict`, { method: 'POST', body: formData });
      if (!response.ok) {
        const err = await response.json();
        throw new Error(err.error || 'Failed to get prediction');
      }
      const data = await response.json();
      setPrediction(data);
      setSuccess('Analysis complete!');
    } catch (err) {
      console.error(err);
      setError(`Error: ${err.message}`);
    } finally {
      setIsProcessing(false);
    }
  };

  // ... (Keep existing getEmotionColor and getEmotionEmoji) ...
  const getEmotionColor = (emotion) => {
    const colors = {
      happy: 'from-yellow-400 to-orange-500',
      sad: 'from-blue-400 to-blue-600',
      angry: 'from-red-500 to-red-700',
      neutral: 'from-gray-400 to-gray-600',
      surprised: 'from-purple-400 to-pink-500',
      scared: 'from-indigo-500 to-purple-700'
    };
    return colors[emotion] || 'from-gray-400 to-gray-600';
  };

  const getEmotionEmoji = (emotion) => {
    const emojis = { happy: '😊', sad: '😢', angry: '😠', neutral: '😐', surprised: '😮', scared: '😨', Silence: '🤫'};
    return emojis[emotion] || '🎭';
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-indigo-900 via-purple-900 to-pink-900 p-6">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <div className="text-center mb-8">
          <div className="flex items-center justify-center gap-3 mb-4">
            <Brain className="w-12 h-12 text-pink-400" />
            <h1 className="text-5xl font-bold text-white">Speech Emotion AI</h1>
          </div>
          <p className="text-purple-200 text-lg">High-Accuracy Emotion & Speaker Detection</p>
          {metrics && (
            <div className="flex items-center justify-center gap-6 mt-4 text-sm text-purple-300">
              <div className="flex items-center gap-2">
                <div className="w-2 h-2 bg-green-400 rounded-full animate-pulse"></div>
                <span>Emo Accuracy: {(metrics.emotion_accuracy * 100).toFixed(1)}%</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="w-2 h-2 bg-teal-400 rounded-full animate-pulse"></div>
                <span>Spk Accuracy: {(metrics.speaker_accuracy * 100).toFixed(1)}%</span>
              </div>
            </div>
          )}
        </div>

        {/* Notifications */}
        {success && (
          <div className="mb-6 bg-green-500/20 border border-green-500/50 rounded-xl p-4 flex items-center gap-3">
            <CheckCircle className="w-6 h-6 text-green-400" />
            <p className="text-green-200">{success}</p>
          </div>
        )}
        {error && (
          <div className="mb-6 bg-red-500/20 border border-red-500/50 rounded-xl p-4 flex items-center gap-3">
            <AlertCircle className="w-6 h-6 text-red-400" />
            <p className="text-red-200">{error}</p>
          </div>
        )}

        {/* Main Interface */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          
          {/* LEFT PANEL - Controls */}
          <div className="lg:col-span-2">
            <div className="bg-white/10 backdrop-blur-lg rounded-2xl p-6 border border-white/20 shadow-2xl">
              {/* Tabs */}
              <div className="flex gap-2 mb-6">
                <button onClick={() => { setActiveTab('record'); clearAudio(); }} className={`flex-1 py-3 px-4 rounded-xl font-semibold transition-all flex items-center justify-center gap-2 ${activeTab === 'record' ? 'bg-gradient-to-r from-pink-500 to-purple-600 text-white shadow-lg' : 'bg-white/5 text-purple-200 hover:bg-white/10'}`}>
                  <Mic className="w-5 h-5" /> Record
                </button>
                <button onClick={() => { setActiveTab('upload'); clearAudio(); }} className={`flex-1 py-3 px-4 rounded-xl font-semibold transition-all flex items-center justify-center gap-2 ${activeTab === 'upload' ? 'bg-gradient-to-r from-pink-500 to-purple-600 text-white shadow-lg' : 'bg-white/5 text-purple-200 hover:bg-white/10'}`}>
                  <Upload className="w-5 h-5" /> Upload
                </button>
              </div>

              {/* Record View */}
              {activeTab === 'record' && (
                <div className="bg-black/20 rounded-xl p-8 text-center space-y-6">
                  {!isRecording && !audioBlob && (
                    <button onClick={startRecording} className="bg-gradient-to-r from-red-500 to-pink-600 text-white px-8 py-4 rounded-full font-semibold hover:scale-105 transition-all flex items-center gap-3 mx-auto">
                      <Mic className="w-6 h-6" /> Start Recording
                    </button>
                  )}
                  {isRecording && (
                    <div>
                      <div className="animate-pulse text-red-300 text-3xl font-mono mb-4">{formatTime(recordingTime)}</div>
                      <button onClick={stopRecording} className="bg-gray-700 text-white px-8 py-4 rounded-full font-semibold flex items-center gap-3 mx-auto">
                        <Pause className="w-6 h-6" /> Stop Recording
                      </button>
                    </div>
                  )}
                  {audioBlob && !isRecording && (
                      <div className="flex flex-col items-center">
                        {/* --- ADDED WAVEFORM HERE --- */}
                        <Waveform isPlaying={isPlaying} /> 
                        
                        <div className="flex gap-3 justify-center">
                          <button onClick={togglePlayback} className="bg-blue-600 text-white px-6 py-3 rounded-full flex gap-2">
                            {isPlaying ? <Pause className="w-5 h-5" /> : <Play className="w-5 h-5" />} {isPlaying ? 'Pause' : 'Play'}
                          </button>
                          <button onClick={clearAudio} className="bg-white/10 text-white px-6 py-3 rounded-full">Clear</button>
                        </div>
                      </div>
                  )}
                </div>
              )}

              {/* Upload View (Drag & Drop + Persistent Audio) */}
              {activeTab === 'upload' && (
                <>
                  {!audioBlob ? (
                    // Drag & Drop Zone
                    <div 
                      onDragOver={handleDragOver}
                      onDragLeave={handleDragLeave}
                      onDrop={handleDrop}
                      onClick={() => fileInputRef.current?.click()} 
                      className={`rounded-xl p-12 text-center cursor-pointer border-2 border-dashed transition-all
                        ${isDragging ? 'border-pink-400 bg-pink-500/10' : 'bg-black/20 border-purple-400/50 hover:border-purple-400'}
                      `}
                    >
                      <Upload className={`w-16 h-16 mx-auto mb-4 ${isDragging ? 'text-pink-300 animate-bounce' : 'text-purple-300'}`} />
                      <p className="text-purple-200 font-medium">
                        {isDragging ? 'Drop audio file here!' : 'Drag & Drop or Click to Upload'}
                      </p>
                      <p className="text-purple-300/50 text-sm mt-2">MP3, WAV, OGG, WebM</p>
                      <input ref={fileInputRef} type="file" accept="audio/*" onChange={handleFileUpload} className="hidden" />
                    </div>
                  ) : (
                    // Persistent Player View for Uploads
                    <div className="bg-black/20 rounded-xl p-8 text-center space-y-4">
                      <div className="flex items-center justify-center gap-2 text-purple-200 mb-4">
                        <Volume2 className="w-6 h-6" />
                        <span className="font-mono truncate max-w-xs">{audioBlob.name || "Uploaded Audio"}</span>
                      </div>
                      
                      {/* --- ADDED WAVEFORM HERE --- */}
                      <Waveform isPlaying={isPlaying} />

                      <div className="flex gap-3 justify-center">
                        <button onClick={togglePlayback} className="bg-blue-600 text-white px-6 py-3 rounded-full flex gap-2 hover:bg-blue-500 transition-colors">
                          {isPlaying ? <Pause className="w-5 h-5" /> : <Play className="w-5 h-5" />} 
                          {isPlaying ? 'Pause' : 'Play'}
                        </button>
                        <button onClick={clearAudio} className="bg-white/10 text-white px-6 py-3 rounded-full hover:bg-white/20 transition-colors flex items-center gap-2">
                          <X className="w-4 h-4" /> Remove
                        </button>
                      </div>
                    </div>
                  )}
                </>
              )}
              
              {/* Audio Player Element */}
              {audioUrl && (
                 <audio ref={audioRef} src={audioUrl} onEnded={() => setIsPlaying(false)} className="hidden" />
              )}

              {/* Analyze Button */}
              {audioBlob && (
                <button onClick={detectEmotion} disabled={isProcessing} className="w-full mt-6 bg-gradient-to-r from-green-500 to-emerald-600 text-white py-4 rounded-xl font-bold text-lg hover:scale-105 transition-all flex items-center justify-center gap-3 shadow-lg">
                  {isProcessing ? <Loader className="animate-spin" /> : <Brain />} {isProcessing ? 'Processing...' : 'Analyze Audio'}
                </button>
              )}
            </div>
          </div>

          {/* RIGHT PANEL - Results */}
          <div className="space-y-6">
            {/* ... (Existing Results Panel Code remains the same) ... */}
            {prediction ? (
              <>
                {/* 1. EMOTION CARD */}
                <div className="bg-white/10 backdrop-blur-lg rounded-2xl p-6 border border-white/20 shadow-xl">
                  <div className="flex items-center gap-3 mb-4">
                    <Brain className="w-6 h-6 text-pink-400" />
                    <h3 className="text-xl font-bold text-white">Emotion</h3>
                  </div>
                  <div className={`bg-gradient-to-br ${getEmotionColor(prediction.mainEmotion)} rounded-xl p-6 mb-4 text-center transform transition-all hover:scale-105`}>
                    <div className="text-5xl mb-2 animate-bounce">{getEmotionEmoji(prediction.mainEmotion)}</div>
                    <h4 className="text-3xl font-bold text-white capitalize drop-shadow-md">{prediction.mainEmotion}</h4>
                    <p className="text-white/90 font-mono mt-1">Conf: {(prediction.confidence * 100).toFixed(1)}%</p>
                  </div>
                  
                  {/* Emotion Probabilities */}
                  <div className="space-y-2 bg-black/20 p-4 rounded-xl">
                      {prediction.allProbabilities.slice(0, 3).map((item, idx) => (
                        <div key={idx} className="flex justify-between text-sm text-purple-200 border-b border-white/5 pb-1 last:border-0">
                           <span className="capitalize">{item.emotion}</span>
                           <span className="font-mono text-purple-100">{(item.probability * 100).toFixed(0)}%</span>
                        </div>
                      ))}
                  </div>
                </div>

                {/* 2. SPEAKER CARD */}
                {analysisSource === 'upload' && prediction.speakerInfo && (
                  <div className="bg-white/10 backdrop-blur-lg rounded-2xl p-6 border border-white/20 shadow-xl">
                    <div className="flex items-center gap-3 mb-4">
                      <User className="w-6 h-6 text-teal-400" />
                      <h3 className="text-xl font-bold text-white">Speaker ID</h3>
                    </div>
                    <div className="bg-gradient-to-br from-teal-500 to-emerald-600 rounded-xl p-6 text-center mb-4 shadow-lg">
                      <User className="w-12 h-12 mx-auto mb-2 text-white" />
                      <h4 className="text-2xl font-bold text-white capitalize">
                        {prediction.speakerInfo.identifiedSpeaker.replace('_', ' ')}
                      </h4>
                      <p className="text-white/90">Conf: {(prediction.speakerInfo.confidence * 100).toFixed(1)}%</p>
                    </div>
                  </div>
                )}

                {/* 3. AUDIO FEATURES CARD */}
                <div className="bg-white/10 backdrop-blur-lg rounded-2xl p-6 border border-white/20 shadow-xl">
                  <div className="flex items-center gap-3 mb-4">
                    <Activity className="w-6 h-6 text-yellow-400" />
                    <h3 className="text-xl font-bold text-white">Features</h3>
                  </div>
                  <div className="grid grid-cols-2 gap-3">
                    {Object.entries(prediction.audioFeatures).map(([key, value]) => (
                      <div key={key} className="bg-black/20 rounded-lg p-2 text-center hover:bg-black/30 transition-colors">
                        <p className="text-purple-300 text-xs capitalize mb-1">{key.split('_')[0]}</p>
                        <p className="text-white font-mono text-sm">{typeof value === 'number' ? value.toFixed(2) : value}</p>
                      </div>
                    ))}
                  </div>
                </div>
              </>
            ) : (
              // Empty State
              <div className="bg-white/10 backdrop-blur-lg rounded-2xl p-8 border border-white/20 shadow-xl text-center h-full flex flex-col justify-center">
                <Brain className="w-16 h-16 mx-auto mb-4 text-purple-300 opacity-50" />
                <p className="text-purple-200 text-lg">Waiting for input...</p>
                <p className="text-purple-400/60 text-sm mt-2">Record or Upload audio to analyze.</p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default SpeechEmotionDetection;