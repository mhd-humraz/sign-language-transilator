# SignSpeak AI — Setup & Run Guide

## Quick Start

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run migrations
python manage.py makemigrations accounts translator
python manage.py migrate

# 4. Create superuser (optional)
python manage.py createsuperuser

# 5. Run server
python manage.py runserver
```

Open http://127.0.0.1:8000 in your browser.

---

## Project Structure

```
signspeak/
├── manage.py
├── requirements.txt
├── signspeak/              ← Django project config
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
│
├── accounts/               ← Auth: register, login, profile
│   ├── models.py           ← UserProfile
│   ├── views.py
│   ├── forms.py
│   └── urls.py
│
├── translator/             ← Core AI app
│   ├── models.py           ← SignLabel, LandmarkSample, UserModel, PredictionLog
│   ├── views.py            ← Dashboard, APIs, recording, recognition
│   ├── urls.py
│   └── ai_pipeline.py      ← MediaPipe features + ML training + prediction
│
├── templates/
│   ├── base.html           ← Dark futuristic UI with sidebar
│   ├── accounts/
│   │   ├── login.html
│   │   └── register.html
│   └── translator/
│       ├── dashboard.html
│       ├── add_sign.html
│       ├── record_sign.html ← Webcam + MediaPipe + auto-capture
│       ├── my_signs.html
│       ├── train_model.html ← RF / KNN / SVM training
│       └── recognize.html   ← Real-time prediction + speech output
│
├── media/
│   └── user_data/          ← Per-user landmark data (auto-created)
│
└── models_dir/             ← Trained .pkl model files (auto-created)
    ├── user_1_model.pkl
    └── user_1_encoder.pkl
```

---

## How It Works

### 1. Sign Recording
- Open webcam → MediaPipe detects 21 hand landmarks (x, y, z)
- Landmarks are normalized (relative to wrist, scaled by hand size)
- 63-dimensional feature vector stored in SQLite per user

### 2. Model Training
- Choose Random Forest / KNN / SVM
- scikit-learn trains on your personal landmark samples
- Model saved as `models_dir/user_{id}_model.pkl`

### 3. Real-Time Recognition
- Webcam → MediaPipe → feature extraction → model.predict()
- Prediction shown on screen + overlaid on camera feed
- Confidence score displayed
- Text-to-Speech using browser's Web Speech API
- Malayalam translation displayed

---

## API Endpoints

| Method | URL | Description |
|--------|-----|-------------|
| POST | `/api/signs/<id>/save-sample/` | Save one landmark frame |
| POST | `/api/signs/<id>/clear-samples/` | Clear all samples |
| POST | `/api/train/` | Train user's model |
| POST | `/api/predict/` | Real-time prediction |
| GET  | `/api/stats/` | User stats JSON |

---

## Recommended Sign Labels to Start

| Label | Display | Malayalam |
|-------|---------|-----------|
| hello | Hello | ഹലോ |
| thank_you | Thank You | നന്ദി |
| yes | Yes | അതെ |
| no | No | ഇല്ല |
| help | Help | സഹായം |
| please | Please | ദയവായി |
| water | Water | വെള്ളം |
| stop | Stop | നിർത്തുക |

---

## Tips for Better Accuracy

- Record **25–40 samples per sign** with slight variations
- **Vary your hand angle** slightly during recording (±10°)
- Use **good lighting** — avoid shadows on your hand
- Keep **background simple** (plain wall behind)
- After adding new signs, **retrain the model**

---

## Future Enhancements

- [ ] LSTM for gesture sequences (temporal modeling)
- [ ] Sentence builder (string signs together)
- [ ] Community dataset sharing
- [ ] Mobile app (React Native + TFLite)
- [ ] Cloud model sync
- [ ] Voice command integration
- [ ] Multi-hand support
- [ ] PostgreSQL for production
- [ ] Celery for async training
