# ============================================================================
# TRAIN.PY - MODEL DEFINITION & TRAINING PIPELINE (WITH SPEAKER ID)
# ============================================================================

import os
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
# Added imports for the report
from sklearn.metrics import classification_report, confusion_matrix
import pickle
import json
import warnings
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, backend as K
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

warnings.filterwarnings('ignore')

# ============================================================================
# 1. SHARED CLASSES (Must be importable by app.py)
# ============================================================================

class EnhancedAudioPreprocessor:
    """Enhanced audio preprocessing for high accuracy"""
    
    def __init__(self, sample_rate=22050, duration=3, augment=False):
        self.sample_rate = sample_rate
        self.duration = duration
        self.max_pad_len = sample_rate * duration
        self.augment = augment
        
    def load_and_preprocess_audio(self, file_path):
        try:
            # Load audio
            audio, sr = librosa.load(file_path, sr=self.sample_rate, duration=self.duration)
            # Trim silence
            audio, _ = librosa.effects.trim(audio, top_db=20)
            # Normalize
            audio = librosa.util.normalize(audio)
            # Pre-emphasis
            audio = librosa.effects.preemphasis(audio)
            
            # Pad or truncate
            if len(audio) < self.max_pad_len:
                pad_len = self.max_pad_len - len(audio)
                audio = np.pad(audio, (0, pad_len), mode='reflect')
            else:
                audio = audio[:self.max_pad_len]
            return audio
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None
    
    def augment_audio(self, audio):
        """Generate variations of the audio"""
        augmented_samples = [audio]
        # White noise
        noise = np.random.randn(len(audio)) * 0.005
        augmented_samples.append(audio + noise)
        # Pitch shift
        try:
            augmented_samples.append(librosa.effects.pitch_shift(audio, sr=self.sample_rate, n_steps=-2))
            augmented_samples.append(librosa.effects.pitch_shift(audio, sr=self.sample_rate, n_steps=2))
        except:
            pass
        return augmented_samples
    
    def extract_comprehensive_features(self, audio):
        """Extract features used for both models"""
        features = {}
        # MFCCs
        mfccs = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=40)
        features['mfcc_mean'] = np.mean(mfccs, axis=1)
        features['mfcc_std'] = np.std(mfccs, axis=1)
        # Mel Spectrogram
        mel = librosa.feature.melspectrogram(y=audio, sr=self.sample_rate, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        features['mel_mean'] = np.mean(mel_db, axis=1)
        features['mel_std'] = np.std(mel_db, axis=1)
        # Chroma
        chroma = librosa.feature.chroma_stft(y=audio, sr=self.sample_rate)
        features['chroma_mean'] = np.mean(chroma, axis=1)
        features['chroma_std'] = np.std(chroma, axis=1)
        # Spectral Features
        spec_cent = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)
        features['spectral_centroid_mean'] = np.mean(spec_cent)
        # Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(audio)
        features['zcr_mean'] = np.mean(zcr)
        # RMS Energy
        rms = librosa.feature.rms(y=audio)
        features['rms_mean'] = np.mean(rms)
        
        # Flatten
        feature_vector = []
        for key in sorted(features.keys()):
            if isinstance(features[key], np.ndarray):
                feature_vector.extend(features[key])
            else:
                feature_vector.append(features[key])
        return np.array(feature_vector)

class AttentionLayer(layers.Layer):
    """Custom attention layer for Emotion Model"""
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
    
    def build(self, input_shape):
        self.W = self.add_weight(name='attention_weight', shape=(input_shape[-1], input_shape[-1]),
                                 initializer='glorot_uniform', trainable=True)
        self.b = self.add_weight(name='attention_bias', shape=(input_shape[-1],),
                                 initializer='zeros', trainable=True)
        super(AttentionLayer, self).build(input_shape)
    
    def call(self, x):
        e = K.tanh(K.dot(x, self.W) + self.b)
        a = K.softmax(e, axis=1)
        output = x * a
        return K.sum(output, axis=1)
    
    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])
    
    def get_config(self):
        return super(AttentionLayer, self).get_config()

class AdvancedEmotionModel:
    def __init__(self, input_shape, num_classes=6):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        
    def build_model(self):
        inputs = layers.Input(shape=(self.input_shape,))
        x = layers.Reshape((self.input_shape, 1))(inputs)
        # CNN Blocks
        x = layers.Conv1D(256, 5, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Conv1D(512, 5, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Dropout(0.3)(x)
        # LSTM & Attention
        x = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(x)
        x = layers.Dropout(0.3)(x)
        x = AttentionLayer()(x)
        # Dense
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.4)(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        self.model = models.Model(inputs=inputs, outputs=outputs)
        self.model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001),
                           loss='categorical_crossentropy', metrics=['accuracy'])
        return self.model

class SpeakerIdentificationModel:
    def __init__(self, input_shape, num_speakers):
        self.input_shape = input_shape
        self.num_speakers = num_speakers
        self.model = None
        
    def build_model(self):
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
            layers.Dense(self.num_speakers, activation='softmax')
        ])
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                      loss='categorical_crossentropy', metrics=['accuracy'])
        self.model = model
        return model

# ============================================================================
# 2. TRAINING LOGIC
# ============================================================================

class EnhancedDatasetLoader:
    def __init__(self, dataset_path, use_augmentation=True):
        self.dataset_path = dataset_path
        self.preprocessor = EnhancedAudioPreprocessor(augment=use_augmentation)
        self.use_augmentation = use_augmentation
        
    def load_ravdess(self):
        # RAVDESS Filename: 03-01-01-01-01-01-01.wav
        emotions = {
            '01': 'neutral', '02': 'neutral', '03': 'happy', '04': 'sad',
            '05': 'angry', '06': 'scared', '07': 'angry', '08': 'surprised'
        }
        data, emo_labels, spk_labels = [], [], []
        
        print("Loading RAVDESS dataset...")
        for root, dirs, files in os.walk(self.dataset_path):
            for file in files:
                if file.endswith('.wav'):
                    parts = file.split('-')
                    if len(parts) >= 7:
                        emotion_code = parts[2]
                        actor_id = parts[6].split('.')[0]
                        
                        if emotion_code in emotions:
                            path = os.path.join(root, file)
                            audio = self.preprocessor.load_and_preprocess_audio(path)
                            if audio is not None:
                                features = self.preprocessor.extract_comprehensive_features(audio)
                                # Add original
                                data.append(features)
                                emo_labels.append(emotions[emotion_code])
                                spk_labels.append(f"Actor_{actor_id}")
                                
                                # Add augmentation (only for training data mostly, but here for both)
                                if self.use_augmentation:
                                    augs = self.preprocessor.augment_audio(audio)
                                    for aug in augs[1:]:
                                        data.append(self.preprocessor.extract_comprehensive_features(aug))
                                        emo_labels.append(emotions[emotion_code])
                                        spk_labels.append(f"Actor_{actor_id}")
                                        
        return np.array(data), np.array(emo_labels), np.array(spk_labels)

def train_system():
    DATASET_PATH = "data/RAVDESS"  # Ensure this path is correct
    
    loader = EnhancedDatasetLoader(DATASET_PATH)
    X, y_emo, y_spk = loader.load_ravdess()
    
    if len(X) == 0:
        print("Error: No data loaded. Check DATASET_PATH.")
        return

    # --- Prepare Labels ---
    # Emotion
    emo_enc = LabelEncoder()
    y_emo_enc = emo_enc.fit_transform(y_emo)
    y_emo_onehot = keras.utils.to_categorical(y_emo_enc)
    
    # Speaker
    spk_enc = LabelEncoder()
    y_spk_enc = spk_enc.fit_transform(y_spk)
    y_spk_onehot = keras.utils.to_categorical(y_spk_enc)
    
    # Scale Features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = np.nan_to_num(X_scaled)
    
    # Split
    X_train, X_test, y_e_train, y_e_test, y_s_train, y_s_test = train_test_split(
        X_scaled, y_emo_onehot, y_spk_onehot, test_size=0.15, random_state=42
    )
    X_train, X_val, y_e_train, y_e_val, y_s_train, y_s_val = train_test_split(
        X_train, y_e_train, y_s_train, test_size=0.15, random_state=42
    )
    
    # --- 1. Train Emotion Model ---
    print("\nTraining Emotion Model...")
    emo_model = AdvancedEmotionModel(input_shape=X_train.shape[1], num_classes=len(emo_enc.classes_))
    emo_model.build_model()
    
    emo_callbacks = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5),
        ModelCheckpoint('emotion_model_high_accuracy.h5', save_best_only=True, monitor='val_accuracy')
    ]
    emo_model.model.fit(X_train, y_e_train, validation_data=(X_val, y_e_val), 
                        epochs=100, batch_size=32, callbacks=emo_callbacks)
    
    # --- 2. Train Speaker Model ---
    print("\nTraining Speaker Model...")
    spk_model = SpeakerIdentificationModel(input_shape=X_train.shape[1], num_speakers=len(spk_enc.classes_))
    spk_model.build_model()
    
    spk_callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ModelCheckpoint('speaker_model.h5', save_best_only=True, monitor='val_accuracy')
    ]
    spk_model.model.fit(X_train, y_s_train, validation_data=(X_val, y_s_val), 
                        epochs=50, batch_size=32, callbacks=spk_callbacks)
    
    # --- Save Everything ---
    print("Saving artifacts...")
    # Models are saved by checkpoints, but let's ensure final save
    emo_model.model.save('emotion_model_high_accuracy.h5')
    spk_model.model.save('speaker_model.h5')
    
    with open('emotion_encoder.pkl', 'wb') as f: pickle.dump(emo_enc, f)
    with open('speaker_encoder.pkl', 'wb') as f: pickle.dump(spk_enc, f)
    with open('scaler.pkl', 'wb') as f: pickle.dump(scaler, f)
    
    # Metrics
    loss, acc_emo = emo_model.model.evaluate(X_test, y_e_test)
    loss, acc_spk = spk_model.model.evaluate(X_test, y_s_test)
    
    metrics = {
        'emotion_accuracy': acc_emo,
        'speaker_accuracy': acc_spk,
        'input_shape': int(X_train.shape[1])
    }
    with open('model_metrics.json', 'w') as f: json.dump(metrics, f)
    
    print(f"\n✅ Done!")
    print(f"Emotion Accuracy: {acc_emo*100:.2f}%")
    print(f"Speaker Accuracy: {acc_spk*100:.2f}%")

    # =========================================================================
    # GENERATE CLASSIFICATION REPORT & CONFUSION MATRIX
    # =========================================================================
    print("\n" + "="*50)
    print("DETAILED EVALUATION REPORT")
    print("="*50)
    
    # Get predictions for test set
    y_pred_probs = emo_model.model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred_probs, axis=1)
    y_true_classes = np.argmax(y_e_test, axis=1)
    
    # Print Report
    print(classification_report(y_true_classes, y_pred_classes, target_names=emo_enc.classes_))
    
    # Print Confusion Matrix
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true_classes, y_pred_classes))
    print("="*50)

if __name__ == "__main__":
    train_system()