"""Log the models already saved in this repository to MLflow.

This does not train anything. It loads the two Keras models the API serves and
the evaluation recorded in model_metrics.json, then writes one MLflow run per
model so the accuracy numbers reported for this project have a run behind them
that anyone can open and inspect.

    python log_existing_run.py          # writes runs to ./mlruns
    mlflow ui --port 5001               # then open http://127.0.0.1:5001
"""

import json
import os

import mlflow
from tensorflow import keras

from train import AttentionLayer

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS_FILE = os.path.join(HERE, 'model_metrics.json')

RUNS = [
    {
        'name': 'emotion-cnn-attention (saved model)',
        'model_file': 'emotion_model_high_accuracy.h5',
        'custom_objects': {'AttentionLayer': AttentionLayer},
        'metric': 'emotion',
    },
    {
        'name': 'speaker-mlp (saved model)',
        'model_file': 'speaker_model.h5',
        'custom_objects': None,
        'metric': 'speaker',
    },
]


def main():
    with open(METRICS_FILE) as f:
        metrics = json.load(f)

    for spec in RUNS:
        model_path = os.path.join(HERE, spec['model_file'])
        model = keras.models.load_model(model_path, custom_objects=spec['custom_objects'])

        with mlflow.start_run(run_name=spec['name']):
            mlflow.log_params({
                'logged_from': 'saved model and recorded evaluation, not a new training run',
                'model_file': spec['model_file'],
                'num_parameters': int(model.count_params()),
                'num_layers': int(len(model.layers)),
                'input_features': int(metrics['input_shape']),
                'output_classes': int(model.output_shape[-1]),
                'keras_version': keras.__version__,
            })
            mlflow.log_metric(
                f"{spec['metric']}/test_accuracy",
                float(metrics[f"{spec['metric']}_accuracy"]),
            )
            mlflow.log_artifact(METRICS_FILE, artifact_path='metrics')
            mlflow.keras.log_model(model, 'model')
            print(f"logged {spec['model_file']} as run '{spec['name']}'")

    print('done: mlflow ui --port 5001')


if __name__ == '__main__':
    main()
