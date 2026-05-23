# ============================================================================
# 2. DATA PREPARATION & PREPROCESSING
# ============================================================================

import os
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle
import warnings
warnings.filterwarnings('ignore')

class AudioPreprocessor:
    """Handle all audio preprocessing tasks"""
    
    def __init__(self, sample_rate=22050, duration=3):
        self.sample_rate = sample_rate
        self.duration = duration
        self.max_pad_len = sample_rate * duration
        
    def load_audio(self, file_path):
        """Load and normalize audio file"""
        try:
            # Load audio
            audio, sr = librosa.load(file_path, sr=self.sample_rate, duration=self.duration)
            
            # Trim silence
            audio, _ = librosa.effects.trim(audio, top_db=25)
            
            # Pad or truncate to fixed length
            if len(audio) < self.max_pad_len:
                audio = np.pad(audio, (0, self.max_pad_len - len(audio)), mode='constant')
            else:
                audio = audio[:self.max_pad_len]
            
            # Normalize
            audio = librosa.util.normalize(audio)
            
            return audio
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None
    
    def extract_features(self, audio):
        """Extract comprehensive audio features"""
        features = {}
        
        # 1. MFCCs (Mel-frequency cepstral coefficients)
        mfccs = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=40)
        features['mfcc_mean'] = np.mean(mfccs, axis=1)
        features['mfcc_std'] = np.std(mfccs, axis=1)
        
        # 2. Chroma features
        chroma = librosa.feature.chroma_stft(y=audio, sr=self.sample_rate)
        features['chroma_mean'] = np.mean(chroma, axis=1)
        features['chroma_std'] = np.std(chroma, axis=1)
        
        # 3. Mel spectrogram
        mel = librosa.feature.melspectrogram(y=audio, sr=self.sample_rate)
        features['mel_mean'] = np.mean(mel, axis=1)
        features['mel_std'] = np.std(mel, axis=1)
        
        # 4. Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)
        features['spectral_centroid_mean'] = np.mean(spectral_centroids)
        features['spectral_centroid_std'] = np.std(spectral_centroids)
        
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=self.sample_rate)
        features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
        features['spectral_rolloff_std'] = np.std(spectral_rolloff)
        
        # 5. Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio)
        features['zcr_mean'] = np.mean(zcr)
        features['zcr_std'] = np.std(zcr)
        
        # 6. RMS Energy
        rms = librosa.feature.rms(y=audio)
        features['rms_mean'] = np.mean(rms)
        features['rms_std'] = np.std(rms)
        
        # 7. Pitch (fundamental frequency)
        pitches, magnitudes = librosa.piptrack(y=audio, sr=self.sample_rate)
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_values.append(pitch)
        
        if len(pitch_values) > 0:
            features['pitch_mean'] = np.mean(pitch_values)
            features['pitch_std'] = np.std(pitch_values)
        else:
            features['pitch_mean'] = 0
            features['pitch_std'] = 0
        
        # Flatten all features into single vector
        feature_vector = []
        for key in sorted(features.keys()):
            if isinstance(features[key], np.ndarray):
                feature_vector.extend(features[key])
            else:
                feature_vector.append(features[key])
        
        return np.array(feature_vector)

# ============================================================================
# 3. DATASET LOADER (RAVDESS/TESS/Custom)
# ============================================================================

class DatasetLoader:
    """Load and prepare emotion dataset"""
    
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.preprocessor = AudioPreprocessor()
        
    def load_ravdess(self):
        """Load RAVDESS dataset"""
        emotions = {
            '01': 'neutral',
            '02': 'neutral',  # calm
            '03': 'happy',
            '04': 'sad',
            '05': 'angry',
            '06': 'scared',
            '07': 'scared',  # disgust -> scared
            '08': 'surprised'
        }
        
        data = []
        labels = []
        speakers = []
        
        for root, dirs, files in os.walk(self.dataset_path):
            for file in files:
                if file.endswith('.wav'):
                    # Parse filename: 03-01-01-01-01-01-01.wav
                    parts = file.split('-')
                    if len(parts) >= 3:
                        emotion_code = parts[2]
                        speaker_id = parts[-1].split('.')[0]
                        
                        if emotion_code in emotions:
                            file_path = os.path.join(root, file)
                            audio = self.preprocessor.load_audio(file_path)
                            
                            if audio is not None:
                                features = self.preprocessor.extract_features(audio)
                                data.append(features)
                                labels.append(emotions[emotion_code])
                                speakers.append(f"Speaker_{speaker_id}")
        
        return np.array(data), np.array(labels), np.array(speakers)
    
    def load_tess(self):
        """Load TESS dataset"""
        emotions_map = {
            'angry': 'angry',
            'disgust': 'scared',
            'fear': 'scared',
            'happy': 'happy',
            'neutral': 'neutral',
            'ps': 'surprised',  # pleasant surprise
            'sad': 'sad'
        }
        
        data = []
        labels = []
        speakers = []
        
        for root, dirs, files in os.walk(self.dataset_path):
            for file in files:
                if file.endswith('.wav'):
                    # Parse filename: YAF_dog_angry.wav
                    parts = file.lower().split('_')
                    if len(parts) >= 3:
                        speaker_id = parts[0]
                        emotion = parts[-1].replace('.wav', '')
                        
                        if emotion in emotions_map:
                            file_path = os.path.join(root, file)
                            audio = self.preprocessor.load_audio(file_path)
                            
                            if audio is not None:
                                features = self.preprocessor.extract_features(audio)
                                data.append(features)
                                labels.append(emotions_map[emotion])
                                speakers.append(f"Speaker_{speaker_id}")
        
        return np.array(data), np.array(labels), np.array(speakers)
    
    def load_dataset(self, dataset_type='ravdess'):
        """Load specified dataset"""
        if dataset_type.lower() == 'ravdess':
            return self.load_ravdess()
        elif dataset_type.lower() == 'tess':
            return self.load_tess()
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")

# ============================================================================
# 4. EMOTION DETECTION MODEL (CNN-LSTM)
# ============================================================================

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

class EmotionDetectionModel:
    """CNN-LSTM model for emotion detection"""
    
    def __init__(self, input_shape, num_classes=6):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None
        
    def build_model(self):
        """Build CNN-LSTM architecture"""
        model = models.Sequential([
            # Reshape for CNN
            layers.Input(shape=(self.input_shape,)),
            layers.Reshape((self.input_shape, 1)),
            
            # CNN layers for feature extraction
            layers.Conv1D(128, kernel_size=5, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.3),
            
            layers.Conv1D(256, kernel_size=5, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.3),
            
            layers.Conv1D(128, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.3),
            
            # LSTM layers for temporal patterns
            layers.LSTM(256, return_sequences=True),
            layers.Dropout(0.3),
            layers.LSTM(128),
            layers.Dropout(0.3),
            
            # Dense layers
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.3),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """Train the model"""
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7),
            ModelCheckpoint('best_emotion_model.h5', monitor='val_accuracy', 
                          save_best_only=True, mode='max')
        ]
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def save_model(self, filepath='emotion_model.h5'):
        """Save trained model"""
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='emotion_model.h5'):
        """Load trained model"""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")

# ============================================================================
# 5. SPEAKER IDENTIFICATION MODEL
# ============================================================================

class SpeakerIdentificationModel:
    """Neural network for speaker identification"""
    
    def __init__(self, input_shape, num_speakers):
        self.input_shape = input_shape
        self.num_speakers = num_speakers
        self.model = None
        
    def build_model(self):
        """Build speaker identification model"""
        model = models.Sequential([
            layers.Input(shape=(self.input_shape,)),
            
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.3),
            
            layers.Dense(self.num_speakers, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """Train speaker identification model"""
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5),
            ModelCheckpoint('best_speaker_model.h5', monitor='val_accuracy', 
                          save_best_only=True, mode='max')
        ]
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def save_model(self, filepath='speaker_model.h5'):
        """Save model"""
        self.model.save(filepath)
    
    def load_model(self, filepath='speaker_model.h5'):
        """Load model"""
        self.model = keras.models.load_model(filepath)

