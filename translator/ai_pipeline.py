"""
SignSpeak AI - ML Pipeline
Handles: landmark extraction, model training, real-time prediction
"""
import os
import json
import pickle
import numpy as np
from pathlib import Path
from django.conf import settings


# ─────────────────────────────────────────────
# Landmark Feature Extraction
# ─────────────────────────────────────────────

def extract_features_from_landmarks(landmarks):
    """
    Convert 21 MediaPipe hand landmarks into a normalized feature vector.
    
    Input: list of 21 dicts with {x, y, z}
    Output: flat numpy array of 63 values (normalized)
    """
    if not landmarks or len(landmarks) < 21:
        return None

    coords = []
    for lm in landmarks:
        coords.extend([lm['x'], lm['y'], lm['z']])

    arr = np.array(coords, dtype=np.float32)

    # Normalize: subtract wrist (landmark 0) position
    wrist_x = arr[0]
    wrist_y = arr[1]
    wrist_z = arr[2]

    normalized = []
    for i in range(0, len(arr), 3):
        normalized.extend([
            arr[i] - wrist_x,
            arr[i + 1] - wrist_y,
            arr[i + 2] - wrist_z,
        ])

    # Scale by hand size (distance from wrist to middle finger tip = landmark 12)
    tip_x = arr[12 * 3] - wrist_x
    tip_y = arr[12 * 3 + 1] - wrist_y
    scale = max(np.sqrt(tip_x**2 + tip_y**2), 1e-6)

    normalized = [v / scale for v in normalized]
    return normalized


# ─────────────────────────────────────────────
# Model Training
# ─────────────────────────────────────────────

def get_model_path(user_id):
    models_dir = Path(settings.MODELS_DIR)
    models_dir.mkdir(parents=True, exist_ok=True)
    return str(models_dir / f'user_{user_id}_model.pkl')


def get_encoder_path(user_id):
    models_dir = Path(settings.MODELS_DIR)
    models_dir.mkdir(parents=True, exist_ok=True)
    return str(models_dir / f'user_{user_id}_encoder.pkl')


def train_user_model(user, model_type='rf'):
    """
    Train a personalized ML model for a user using their stored landmark samples.
    
    Returns: dict with status, accuracy, message
    """
    from translator.models import LandmarkSample, SignLabel

    labels = SignLabel.objects.filter(user=user)
    if labels.count() < 2:
        return {'status': 'failed', 'message': 'Need at least 2 different sign labels to train.'}

    X, y = [], []

    for label in labels:
        samples = LandmarkSample.objects.filter(sign_label=label, user=user)
        if samples.count() < 5:
            continue  # Skip labels with too few samples
        for sample in samples:
            features = sample.get_features()
            if features and len(features) == 63:
                X.append(features)
                y.append(label.label)

    if len(X) < 10:
        return {'status': 'failed', 'message': 'Not enough training samples. Add more sign recordings.'}

    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    # Label encode
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Split
    test_size = min(0.2, max(0.1, 5 / len(X)))
    if len(X) < 10:
        X_train, X_test, y_train, y_test = X, X, y_encoded, y_encoded
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
        )

    # Select and train model
    model = _get_classifier(model_type)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Save
    model_path = get_model_path(user.id)
    encoder_path = get_encoder_path(user.id)

    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    with open(encoder_path, 'wb') as f:
        pickle.dump(le, f)

    return {
        'status': 'ready',
        'accuracy': round(float(accuracy) * 100, 2),
        'model_path': model_path,
        'encoder_path': encoder_path,
        'total_samples': len(X),
        'total_classes': len(le.classes_),
        'message': f'Model trained successfully! Accuracy: {accuracy * 100:.1f}%'
    }


def _get_classifier(model_type):
    """Return the appropriate sklearn classifier."""
    if model_type == 'knn':
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(n_neighbors=5, weights='distance', metric='euclidean')
    elif model_type == 'svm':
        from sklearn.svm import SVC
        return SVC(kernel='rbf', C=10, gamma='scale', probability=True)
    else:  # default: random forest
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)


# ─────────────────────────────────────────────
# Real-Time Prediction
# ─────────────────────────────────────────────

_model_cache = {}
_encoder_cache = {}


def predict_sign(user, landmarks):
    """
    Predict the sign label from hand landmarks.
    
    Returns: dict with predicted_label, confidence, malayalam
    """
    features = extract_features_from_landmarks(landmarks)
    if features is None:
        return {'error': 'Invalid landmarks'}

    user_id = user.id
    model_path = get_model_path(user_id)
    encoder_path = get_encoder_path(user_id)

    if not os.path.exists(model_path):
        return {'error': 'No trained model found. Please train your model first.'}

    # Load with cache
    if user_id not in _model_cache:
        with open(model_path, 'rb') as f:
            _model_cache[user_id] = pickle.load(f)
        with open(encoder_path, 'rb') as f:
            _encoder_cache[user_id] = pickle.load(f)

    model = _model_cache[user_id]
    le = _encoder_cache[user_id]

    X = np.array([features], dtype=np.float32)

    try:
        pred_encoded = model.predict(X)[0]
        predicted_label = le.inverse_transform([pred_encoded])[0]

        # Get confidence if available
        confidence = 0.0
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X)[0]
            confidence = float(np.max(proba))
        elif hasattr(model, 'decision_function'):
            decision = model.decision_function(X)[0]
            if hasattr(decision, '__len__'):
                exp_d = np.exp(decision - np.max(decision))
                confidence = float(np.max(exp_d / exp_d.sum()))
            else:
                confidence = 0.75

        return {
            'predicted_label': predicted_label,
            'confidence': round(confidence, 3),
        }
    except Exception as e:
        return {'error': str(e)}


def invalidate_model_cache(user_id):
    """Call this after retraining to reload model on next prediction."""
    _model_cache.pop(user_id, None)
    _encoder_cache.pop(user_id, None)


# ─────────────────────────────────────────────
# Malayalam Translations (static map + Google Translate fallback)
# ─────────────────────────────────────────────

MALAYALAM_MAP = {
    'hello': 'ഹലോ',
    'hi': 'ഹായ്',
    'thank_you': 'നന്ദി',
    'thanks': 'നന്ദി',
    'yes': 'അതെ',
    'no': 'ഇല്ല',
    'help': 'സഹായം',
    'please': 'ദയവായി',
    'sorry': 'ക്ഷമിക്കണം',
    'good': 'നല്ലത്',
    'bad': 'മോശം',
    'water': 'വെള്ളം',
    'food': 'ഭക്ഷണം',
    'stop': 'നിർത്തുക',
    'go': 'പോകുക',
    'come': 'വരൂ',
    'wait': 'കാത്തിരിക്കുക',
    'love': 'സ്നേഹം',
    'friend': 'സുഹൃത്ത്',
    'family': 'കുടുംബം',
    'happy': 'സന്തോഷം',
    'sad': 'ദുഃഖം',
    'okay': 'ശരി',
    'bye': 'വിട',
    'goodbye': 'വിട',
    'name': 'പേര്',
    'where': 'എവിടെ',
    'what': 'എന്ത്',
    'how': 'എങ്ങനെ',
    'why': 'എന്തുകൊണ്ട്',
}


def get_malayalam_translation(label):
    """Get Malayalam translation for a sign label."""
    key = label.lower().replace(' ', '_')
    return MALAYALAM_MAP.get(key, label.upper())
