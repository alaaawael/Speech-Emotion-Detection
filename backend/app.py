# ============================================================================
# APP.PY - FLASK API (VOICE BAND SILENCE FILTER)
# ============================================================================

from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import json
import shutil
import pickle
import numpy as np
import tensorflow as tf
from pydub import AudioSegment
import librosa 
import scipy.signal as signal

# Import classes
from train import EnhancedAudioPreprocessor, AttentionLayer, SpeakerIdentificationModel

# --- FFMPEG CONFIGURATION ---
# pydub shells out to ffmpeg and ffprobe. Resolve them from PATH so the API runs
# on macOS and Linux, allow an explicit override through FFMPEG_PATH /
# FFPROBE_PATH, and keep the old Windows binaries next to this file working.
def _resolve_binary(env_var, name):
    override = os.environ.get(env_var)
    if override:
        return override
    found = shutil.which(name)
    if found:
        return found
    legacy = os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".exe")
    if os.path.exists(legacy):
        return legacy
    return name

AudioSegment.converter = _resolve_binary("FFMPEG_PATH", "ffmpeg")
AudioSegment.ffmpeg = AudioSegment.converter
AudioSegment.ffprobe = _resolve_binary("FFPROBE_PATH", "ffprobe")

app = Flask(__name__)
CORS(app)

emotion_model = None
speaker_model = None
emotion_encoder = None
speaker_encoder = None
scaler = None
metrics = None
preprocessor = EnhancedAudioPreprocessor(augment=False)

def load_all_models():
    global emotion_model, speaker_model, emotion_encoder, speaker_encoder, scaler, metrics
    print("Loading system...")
    try:
        if not os.path.exists('model_metrics.json'):
            print("❌ Run train.py first.")
            return

        with open('model_metrics.json', 'r') as f: metrics = json.load(f)
        with open('emotion_encoder.pkl', 'rb') as f: emotion_encoder = pickle.load(f)
        with open('speaker_encoder.pkl', 'rb') as f: speaker_encoder = pickle.load(f)
        with open('scaler.pkl', 'rb') as f: scaler = pickle.load(f)

        emotion_model = tf.keras.models.load_model(
            'emotion_model_high_accuracy.h5', 
            custom_objects={'AttentionLayer': AttentionLayer}
        )

        speaker_model = SpeakerIdentificationModel(
            input_shape=metrics.get('input_shape', 180),
            num_speakers=len(speaker_encoder.classes_)
        )
        speaker_model.model = tf.keras.models.load_model('speaker_model.h5')

        print("✅ Models loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading models: {e}")

load_all_models()

@app.route('/api/predict', methods=['POST'])
def predict():
    if not emotion_model: return jsonify({'error': 'System not ready'}), 500
    
    temp_dir = os.path.join(os.getcwd(), 'temp_uploads')
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)
        
    saved_path = None
    processed_path = None

    try:
        if 'audio' not in request.files: return jsonify({'error': 'No file'}), 400
        file = request.files['audio']
        
        filename = "input_" + str(np.random.randint(100000)) + ".webm"
        saved_path = os.path.join(temp_dir, filename)
        file.save(saved_path)
            
        processed_path = saved_path.replace('.webm', '.wav')
        
        try:
            audio_seg = AudioSegment.from_file(saved_path)
            audio_seg = audio_seg.set_frame_rate(22050).set_channels(1)
            audio_seg.export(processed_path, format="wav")
        except Exception as e:
            if not (shutil.which(AudioSegment.converter) or os.path.exists(AudioSegment.converter)):
                return jsonify({'error': 'ffmpeg not found. Install it or set FFMPEG_PATH.'}), 500
            return jsonify({'error': f'FFmpeg error: {str(e)}'}), 500
        
        # Load Raw Audio
        try:
            raw_audio, sr = librosa.load(processed_path, sr=22050)
        except Exception as e:
            return jsonify({'error': 'Librosa failed to load audio'}), 400
            
        # --- NEW: VOICE BAND FILTER ---
        # 1. Filter out Rumble (<300Hz) and Hiss (>3400Hz)
        # This leaves ONLY the frequencies where human voice exists.
        sos = signal.butter(4, [300, 3400], btype='bandpass', fs=sr, output='sos')
        filtered_audio = signal.sosfilt(sos, raw_audio)
        
        # 2. Measure Energy of the Voice Band ONLY
        voice_rms = float(np.sqrt(np.mean(filtered_audio**2)))
        
        # 3. Measure Spikiness (Crest Factor) on Raw Audio
        raw_peak = float(np.max(np.abs(raw_audio)))
        raw_rms = float(np.sqrt(np.mean(raw_audio**2)))
        crest_factor = raw_peak / raw_rms if raw_rms > 0 else 0
        
        print(f"DEBUG: Voice_RMS={voice_rms:.4f}, Raw_Crest={crest_factor:.2f}")

        is_silence = False
        
        # LOGIC GATES:
        # A. If the Voice Band is empty (RMS < 0.002), it is definitely silence.
        if voice_rms < 0.002:
            print(">> Detected: No Voice Energy")
            is_silence = True
            
        # B. If Voice Band is weak (RMS < 0.015) AND it's not spiky (Crest < 4), it's background noise.
        # (Real speech is spiky/bursty, noise is flat).
        elif voice_rms < 0.015 and crest_factor < 4.0:
            print(">> Detected: Flat Background Noise")
            is_silence = True

        if is_silence:
            return jsonify({
                'mainEmotion': 'Silence',
                'confidence': 0.0,
                'allProbabilities': [],
                'speakerInfo': { 'identifiedSpeaker': 'None', 'confidence': 0.0, 'allSpeakers': [] },
                'audioFeatures': {'energy': voice_rms, 'mfcc': 0.0}
            })
        
        # -----------------------------
        
        # Process for AI
        audio = preprocessor.load_and_preprocess_audio(processed_path)
        if audio is None: return jsonify({'error': 'Preprocessing failed'}), 400

        feat = preprocessor.extract_comprehensive_features(audio)
        feat_scaled = scaler.transform(feat.reshape(1, -1))
        
        # Predict
        emo_probs = emotion_model.predict(feat_scaled, verbose=0)[0]
        emo_idx = np.argmax(emo_probs)
        emotion = emotion_encoder.inverse_transform([emo_idx])[0]
        
        spk_probs = speaker_model.model.predict(feat_scaled, verbose=0)[0]
        spk_idx = np.argmax(spk_probs)
        speaker = speaker_encoder.inverse_transform([spk_idx])[0]
        
        # Format Results
        all_emotions = [{'emotion': str(emotion_encoder.inverse_transform([i])[0]), 
                         'probability': float(p)} for i, p in enumerate(emo_probs)]
        all_emotions.sort(key=lambda x: x['probability'], reverse=True)
        
        all_speakers = [{'name': str(speaker_encoder.inverse_transform([i])[0]), 
                         'confidence': float(p)} for i, p in enumerate(spk_probs)]
        all_speakers.sort(key=lambda x: x['confidence'], reverse=True)
        
        return jsonify({
            'mainEmotion': emotion,
            'confidence': float(emo_probs[emo_idx]),
            'allProbabilities': all_emotions,
            'speakerInfo': {
                'identifiedSpeaker': speaker,
                'confidence': float(spk_probs[spk_idx]),
                'allSpeakers': all_speakers[:5] 
            },
            'audioFeatures': {'mfcc': float(np.mean(feat[:40])), 'energy': voice_rms}
        })
        
    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
        return jsonify({'error': str(e)}), 500
        
    finally:
        try:
            if saved_path and os.path.exists(saved_path): os.remove(saved_path)
            if processed_path and os.path.exists(processed_path): os.remove(processed_path)
        except: pass

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    return jsonify(metrics or {})

if __name__ == '__main__':
    print("=" * 80)
    print("🎙️  API RUNNING - VOICE BAND FILTER ACTIVE")
    print("   (Focuses on 300Hz-3400Hz frequencies)")
    print("=" * 80)
    app.run(host='0.0.0.0', port=5000, debug=True)