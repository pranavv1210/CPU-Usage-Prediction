import math
import pandas as pd
import joblib
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Load the trained model
model = joblib.load('model.joblib')

REQUIRED_FIELDS = (
    'cpu_request',
    'mem_request',
    'cpu_limit',
    'mem_limit',
    'runtime_minutes',
)


def parse_prediction_inputs(data):
    missing = [field for field in REQUIRED_FIELDS if field not in data]
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")

    values = {}
    for field in REQUIRED_FIELDS:
        try:
            value = float(data[field])
        except (TypeError, ValueError):
            raise ValueError("All inputs must be numeric.") from None
        if not math.isfinite(value) or value < 0:
            raise ValueError("All inputs must be finite, non-negative numbers.")
        values[field] = [value]
    return pd.DataFrame(values)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        df_processed = parse_prediction_inputs(request.form)
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400

    try:
        prediction = model.predict(df_processed)[0]
        return jsonify({'prediction': float(prediction)})
    except Exception:
        app.logger.exception("CPU prediction failed")
        return jsonify({'error': 'Prediction could not be completed.'}), 500


if __name__ == '__main__':
    app.run(debug=False, port=5000)
