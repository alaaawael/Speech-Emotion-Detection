# Speech Emotion Detection

Record a few seconds of speech in the browser and get back the speaker's emotion and identity, served by a Flask API running two trained models.

![Upload screen](images/speech-emotion-home.png)

The upload screen with the recorder, the file upload tab and an empty result panel.

![Prediction result](images/speech-emotion-prediction.png)

The result panel for a demo clip from the RAVDESS dataset: Angry at 87.9% confidence and speaker Actor 01.
<!-- Live URL: once deployed, put it here as "**Live demo:** https://..." -->

## What it does

A voice recording goes to a Flask endpoint, gets cleaned up and turned into features, and comes back as two predictions: which of the supported emotions the speaker sounds like, and which known speaker it is. The front end handles recording, uploading, and showing the result, so the whole loop works without touching a terminal.

Two models do the work: a CNN with an attention layer for emotion, and a second network for speaker identity. Around them sits what makes the result usable, from turning raw audio into the feature shape the models expect to keeping both loaded once at startup instead of on every request.

## Features

- Emotion classification across the trained emotion classes, **74.3% test accuracy**
- Speaker identification across the enrolled speakers, **96.5% test accuracy**
- Audio preprocessing with silence trimming and band filtering before inference
- Flask REST API with health, metrics, emotion list, speaker list and prediction endpoints
- React front end with recording, upload, loading state and result display
- Models, scalers and label encoders loaded once at startup

## API

| Method | Endpoint | What it returns |
| --- | --- | --- |
| GET | `/api/health` | Service status and whether the models are loaded |
| GET | `/api/metrics` | Accuracy of both models from `model_metrics.json` |
| GET | `/api/emotions` | The emotion labels the model can return |
| GET | `/api/speakers` | The speakers the model was trained on |
| POST | `/api/predict` | Emotion, speaker, confidence scores for an uploaded audio file |

## Tech stack

- **Backend:** Python, Flask, flask-cors, TensorFlow / Keras, librosa, pydub, scikit-learn, numpy, pandas
- **Frontend:** React 19, Vite 7, Tailwind CSS 3, lucide-react
- **Models:** a CNN with an attention layer for emotion, a second Keras model for speaker identification

## Project structure

```
Speech-Emotion-Detection/
├── backend/
│   ├── app.py                      # Flask app, all endpoints
│   ├── run.py                      # entry point, starts the API on port 5000
│   ├── train.py                    # preprocessing, model definition and training
│   ├── models.py                   # model architecture helpers
│   ├── model_metrics.json          # saved accuracy of both models
│   ├── emotion_model_high_accuracy.h5
│   ├── speaker_model.h5
│   ├── emotion_encoder.pkl         # label encoder for emotions
│   ├── speaker_encoder.pkl         # label encoder for speakers
│   ├── scaler.pkl                  # feature scaler fitted during training
│   ├── data/                       # training audio, one folder per class
│   └── models/                     # saved checkpoints
├── frontend/
│   ├── src/App.jsx                 # the whole UI: recorder, upload, results
│   ├── src/App.css
│   ├── index.html
│   ├── tailwind.config.js
│   └── package.json
└── requirements.txt                # backend dependencies
```

## Setup

### Backend

```bash
git clone https://github.com/alaaawael/Speech-Emotion-Detection.git
cd Speech-Emotion-Detection

python -m venv venv
# Windows: venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

`pydub` needs **ffmpeg** to read audio files. Install it on your system rather than committing the binaries:

- Windows: `winget install ffmpeg`, or download a build and add its `bin` folder to `PATH`
- macOS: `brew install ffmpeg`
- Ubuntu / Debian: `sudo apt install ffmpeg`

`backend/app.py` resolves `ffmpeg` and `ffprobe` from your `PATH`, so installing ffmpeg as above is enough. To point it at a specific binary, set `FFMPEG_PATH` (and optionally `FFPROBE_PATH`); if neither is found it falls back to `ffmpeg.exe` / `ffprobe.exe` next to `app.py`.

If the `.h5` model files are not present, train them first:

```bash
cd backend
python train.py
```

Then start the API:

```bash
python run.py
```

The service listens on `http://localhost:5000` and prints the endpoint list on startup.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Vite serves the UI on `http://localhost:5173`. If the API is not on `localhost:5000`, update the base URL at the top of `src/App.jsx`.

## Experiment tracking

The accuracy numbers in this README came from a training run whose console output is gone. What survives is the saved model and the evaluation recorded in `backend/model_metrics.json`, and `backend/log_existing_run.py` puts those into MLflow so the numbers have a run behind them that anyone can open:

```bash
cd backend
python log_existing_run.py     # one run per model, written to ./mlruns
mlflow ui --port 5001          # the API already uses 5000
```

The UI at `http://127.0.0.1:5001` shows two runs, `emotion-cnn-attention (saved model)` and `speaker-mlp (saved model)`. Each one logs the model file it was loaded from, its parameter count, its layer count, the 363-feature input width and the class count, plus the recorded test accuracy: 0.743 for emotion and 0.965 for speaker. `model_metrics.json` and the Keras model are attached as artifacts. This logs the saved models and their recorded evaluation, not a new training run: no audio is read and nothing is retrained.

![An MLflow run for the saved emotion model, with its parameters and recorded test accuracy](images/mlflow-run.png)

![The same run's artifacts, with the Keras model attached](images/mlflow-artifacts.png)

Training logs itself the same way when asked, and does nothing extra otherwise:

```bash
python train.py --mlflow                     # params, per-epoch loss and accuracy, final test metrics
python train.py --mlflow --mlflow-log-model  # the same, plus the two trained models as artifacts
```

Without the flag, `python train.py` behaves exactly as before. If mlflow is not installed the script says so in one line and carries on, and runs go to `./mlruns`, which is git-ignored, so no weights or run data enter the repository.

## Usage

Record a clip in the browser and press predict, or call the API directly:

```bash
curl -X POST http://localhost:5000/api/predict \
  -F "audio=@backend/data/happy/sample_01.wav"
```

Example response:

```json
{
  "emotion": "happy",
  "emotion_confidence": 0.91,
  "speaker": "speaker_2",
  "speaker_confidence": 0.97
}
```

Check the models are loaded before testing the UI:

```bash
curl http://localhost:5000/api/health
curl http://localhost:5000/api/metrics
```

## Results

| Model | Test accuracy |
| --- | --- |
| Emotion classifier | 74.3% |
| Speaker identification | 96.5% |

Speaker identification is the easier task because each speaker has a distinct voice signature. Emotion is harder: the same person can sound different from one recording to the next, and the classes overlap (bored vs neutral, calm vs sad).

## Error analysis

What the stored evaluation can and cannot say about mistakes.

For the model this app serves, the saved evaluation in `backend/model_metrics.json` is three numbers: emotion accuracy 74.3%, speaker accuracy 96.5%, and a 363-feature input. There is no per-class precision, recall or F1 for it and no confusion matrix, so nothing here can tell you which emotions get confused with which. `train.py` does print a full `classification_report` and a confusion matrix at the end of training, but only to the console. They were never written to a file, so they went with the run.

One earlier run did save its matrix. It is at `backend/models/model_metrics.json`, and it is worth reading, though not as a pattern of confusions. Emotion accuracy there was 26.7% and weighted F1 0.113, over 288 test samples:

| true \ predicted | angry | happy | neutral | sad | scared | surprised |
| --- | --- | --- | --- | --- | --- | --- |
| angry | 0 | 0 | 0 | 0 | 38 | 0 |
| happy | 0 | 0 | 0 | 0 | 38 | 0 |
| neutral | 0 | 0 | 0 | 0 | 58 | 0 |
| sad | 0 | 0 | 0 | 0 | 39 | 0 |
| scared | 0 | 0 | 0 | 0 | 77 | 0 |
| surprised | 0 | 0 | 0 | 0 | 38 | 0 |

Every sample landed on `scared`, and 77 of 288 is 26.7%, exactly the accuracy: the model had stopped discriminating and was answering with the largest class. Its speaker model in the same file scored 89.6%, so the features were still usable and the emotion head is what collapsed. That is the failure worth watching for, because it looks like a number rather than an error.

Two things in the pipeline also make the reported accuracies generous:

- Audio is augmented (white noise, pitch shifted by two semitones) before the train/test split, so a recording and its variants can land on both sides of it, and the same actor is in train and test by construction. 74.3% is therefore not a speaker-independent result and is not comparable to published RAVDESS numbers.
- The loader maps eight RAVDESS emotion codes onto six labels: `01` and `02` both become `neutral`, and `05` and `07` both become `angry` (in RAVDESS that is neutral with calm, and angry with disgust). Those pairs cannot be told apart by the labels, so any confusion between them belongs to the label map, not the model.

What I would measure next: per-class precision, recall and F1 for the current model, plus its matrix; accuracy per actor, which would show whether one voice drags the average; and a speaker-independent split with augmentation applied only on the training side. Two lines would keep the report next time, `classification_report(..., output_dict=True)` written out beside `model_metrics.json` and the matrix as a small PNG, and a check that fails a run when one class takes more than 80% of the predictions would have caught the run above before it was saved.

## What I learned

- Turning raw audio into model input: trimming silence, extracting features, and keeping training and inference preprocessing identical.
- Loading heavy models once at startup instead of per request, and why that decides whether the API is usable.
- Serving a model over HTTP with Flask, handling multipart file uploads, and dealing with CORS between two dev servers.
- Keeping label encoders and scalers in sync with the model that was trained on them.

## What is next

- Wrap the backend in Docker so a reviewer can run it with one command.
- Add pytest tests for the preprocessing functions and the predict endpoint.
- Deploy the API and the front end and put the live link at the top of this README.
- Add a simple request log table so predictions can be reviewed later.
- Show a confidence bar per emotion instead of only the top label.

## Notes

The ffmpeg Windows binaries (`ffmpeg.exe`, `ffplay.exe`, `ffprobe.exe`, about 300 MB together) do not belong in the repository. Install ffmpeg on your system as shown in Setup instead. The model checkpoints stay because the API loads them, and `train.py` can regenerate them if they are missing.
