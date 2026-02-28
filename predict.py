"""
Sonar Rock vs Mine Predictor
Usage: python predict.py

Predicts whether a sonar signal return is from a Rock (R) or Mine (M).
"""

import numpy as np
import os

# Try to load saved model, otherwise train fresh
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'sonar_model.pkl')
DATA_PATH  = os.path.join(os.path.dirname(__file__), '..', 'data', 'sonar_data.csv')


def load_model():
    """Load model from disk, or train a new one if not found."""
    try:
        import joblib
        model = joblib.load(MODEL_PATH)
        print(" Model loaded from disk.")
        return model
    except FileNotFoundError:
        print(" Saved model not found. Training a new model...")
        return train_model()


def train_model():
    """Train and save a fresh Logistic Regression model."""
    import pandas as pd
    import joblib
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score

    df = pd.read_csv("sonar_data.csv", header=None)
    X = df.drop(columns=[60])
    y = df[60]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.1, stratify=y, random_state=1
    )
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    train_acc = accuracy_score(model.predict(X_train), y_train)
    test_acc  = accuracy_score(model.predict(X_test), y_test)
    print(f"   Training Accuracy: {train_acc*100:.2f}%")
    print(f"   Testing  Accuracy: {test_acc*100:.2f}%")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("   Model saved to models/sonar_model.pkl")
    return model


def predict(sonar_reading, model):
    """
    Predict Rock or Mine from a sonar reading.

    Parameters:
        sonar_reading : tuple/list of 60 floats — sonar frequency values
        model         : trained sklearn model

    Returns:
        dict with 'label', 'description', and 'confidence'
    """
    if len(sonar_reading) != 60:
        raise ValueError(f"Expected 60 features, got {len(sonar_reading)}")

    input_array    = np.asarray(sonar_reading).reshape(1, -1)
    prediction     = model.predict(input_array)[0]
    probability    = model.predict_proba(input_array)[0]
    confidence     = round(float(max(probability)) * 100, 1)

    return {
        'label':       prediction,
        'description': 'ROCK '  if prediction == 'R' else 'MINE ',
        'confidence':  confidence
    }


if __name__ == '__main__':
    print("=" * 50)
    print("  Sonar Rock vs Mine Detection System")
    print("=" * 50)

    model = load_model()
    print()

    # --- Example 1: Known Rock (row 5 from dataset) ---
    rock_sample = (
        0.0762, 0.0666, 0.0481, 0.0394, 0.0590, 0.0649, 0.1209, 0.2467,
        0.3564, 0.4459, 0.4152, 0.3952, 0.4256, 0.4135, 0.4528, 0.5326,
        0.7306, 0.6193, 0.2032, 0.4636, 0.4148, 0.4292, 0.5730, 0.5399,
        0.3161, 0.2285, 0.6995, 1.0000, 0.7262, 0.4724, 0.5103, 0.5459,
        0.2881, 0.0981, 0.1951, 0.4181, 0.4604, 0.3217, 0.2828, 0.2430,
        0.1979, 0.2444, 0.1847, 0.0841, 0.0692, 0.0528, 0.0357, 0.0085,
        0.0230, 0.0046, 0.0156, 0.0031, 0.0054, 0.0105, 0.0110, 0.0015,
        0.0072, 0.0048, 0.0107, 0.0094
    )

    # --- Example 2: Known Mine (row 1 from dataset) ---
    mine_sample = (
        0.0200, 0.0371, 0.0428, 0.0207, 0.0954, 0.0986, 0.1539, 0.1601,
        0.3109, 0.2111, 0.1609, 0.1582, 0.2238, 0.0645, 0.0660, 0.2273,
        0.3100, 0.2999, 0.5078, 0.4797, 0.5783, 0.5071, 0.4328, 0.5550,
        0.6711, 0.6415, 0.7104, 0.8080, 0.6791, 0.3857, 0.1307, 0.2604,
        0.5121, 0.7547, 0.8537, 0.8507, 0.6692, 0.6097, 0.4943, 0.2744,
        0.0510, 0.2834, 0.2825, 0.4256, 0.2641, 0.1386, 0.1051, 0.1343,
        0.0383, 0.0324, 0.0232, 0.0027, 0.0065, 0.0159, 0.0072, 0.0167,
        0.0180, 0.0084, 0.0090, 0.0032
    )

    for i, (label, sample) in enumerate([("Sample 1", rock_sample), ("Sample 2", mine_sample)], 1):
        result = predict(sample, model)
        print(f"[{label}]")
        print(f"  Prediction : {result['description']}")
        print(f"  Confidence : {result['confidence']}%")
        print()
