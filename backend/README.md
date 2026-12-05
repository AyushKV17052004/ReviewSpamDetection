# ReviewGuard — Backend API

Flask-based Machine Learning inference server for hotel review spam and deceptive opinion detection.

## Architecture

The backend serves a trained Scikit-learn Pipeline consisting of:
1. **`TfidfVectorizer`**:
   - `lowercase=True`
   - `ngram_range=(1, 2)` (Unigrams and Bigrams)
   - `min_df=2`
2. **`LogisticRegression`**:
   - `C=1.0`
   - `max_iter=1000`
   - `random_state=42`

The pipeline is loaded once on server startup from `hotel_review_model.joblib`.

## Dataset
- **Dataset**: Ott et al. Deceptive Opinion Spam corpus (`deceptive-opinion.csv` / `dataset.csv`)
- **Total samples**: 1,600 balanced reviews (800 truthful, 800 deceptive)
- **Held-out test set accuracy**: 91.88% (F1-Score: 0.9187, stratified 80/20 train/test split)

## Setup & Running

### 1. Requirements
Python 3.10+ (tested on Python 3.13) with dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run the Development Server
```bash
python app.py
```
By default, the server listens at `http://127.0.0.1:5000`.

Environment Variables:
- `PORT`: Server port (default: `5000`)
- `HOST`: Server host (default: `127.0.0.1`)
- `CORS_ORIGINS`: Comma-separated list of allowed origins (default: `*`)
- `FLASK_DEBUG`: Set to `0` or `1` (default: `0`)

### 3. Evaluate or Retrain Model
```bash
# Evaluate existing saved model
python train_model.py --evaluate

# Force re-train on dataset and overwrite model
python train_model.py --force
```

## API Endpoints

### 1. GET `/`
Confirms API service is online.
```json
{
  "status": "online",
  "service": "ReviewGuard Hotel Review Spam Detection API",
  "version": "1.0.0"
}
```

### 2. GET `/health`
Health check and loaded model metadata.
```json
{
  "status": "healthy",
  "model_loaded": true,
  "classes": ["deceptive", "truthful"],
  "model_type": "Pipeline (TFIDF + CLF)"
}
```

### 3. POST `/predict`
Predict authenticity of a hotel review.

**Request:**
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"review": "The hotel was clean and the staff was friendly."}'
```

**Response:**
```json
{
  "prediction": "truthful",
  "display_label": "Likely Genuine",
  "confidence": 64.12,
  "probabilities": {
    "deceptive": 35.88,
    "truthful": 64.12
  },
  "review": "The hotel was clean and the staff was friendly."
}
```
