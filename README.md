# ReviewGuard — Full-Stack Hotel Review Spam Detection

A production-quality full-stack machine learning web application that analyzes hotel customer reviews to detect potentially deceptive opinions using Natural Language Processing (NLP) and supervised classification.

Built with **React (Vite)**, **Tailwind CSS**, **Python (Flask)**, and **Scikit-learn**.

---

## 1. Project Overview

Online travel agencies (TripAdvisor, Yelp, Google) are often targets for deceptive reviews (astroturfing, promotional exaggeration, or competitor sabotage). **ReviewGuard** provides instant probabilistic review analysis by inspecting textual unigrams and bigrams through a trained Scikit-learn Pipeline.

### Benchmark Dataset & Model Performance
- **Dataset**: Ott et al. Deceptive Opinion Spam Corpus (1,600 balanced Chicago hotel reviews: 800 truthful, 800 deceptive).
- **Model**: Scikit-learn Pipeline combining `TfidfVectorizer` and `LogisticRegression`.
- **Held-Out Test Set Accuracy**: **91.88%** (F1-score: **0.9187**, stratified 80/20 train/test split).
- **Classes**:
  - `truthful` → Displayed as **Likely Genuine**
  - `deceptive` → Displayed as **Potentially Deceptive**

---

## 2. Architecture

```
┌────────────────────────────────────────────────────────┐
│                   React + Tailwind Frontend             │
│        (Vite Dev Server @ http://127.0.0.1:5173)       │
└───────────────────────────┬────────────────────────────┘
                            │
               HTTP POST /predict (JSON payload)
               HTTP GET  /health  (Service heartbeat)
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│                   Flask Backend API                     │
│         (REST API @ http://127.0.0.1:5000)             │
│  - Input validation (schema, types, empty/length checks)│
│  - CORS origin verification                            │
│  - Graceful internal error boundaries                  │
└───────────────────────────┬────────────────────────────┘
                            │
                    Fitted Pipeline
                            │
                            ▼
┌────────────────────────────────────────────────────────┐
│              Scikit-learn ML Pipeline                  │
│  1. TfidfVectorizer (lowercase, n-grams 1-2, min_df=2)  │
│  2. LogisticRegression (C=1.0, max_iter=1000, seed=42) │
│  - Persisted in: backend/hotel_review_model.joblib     │
└────────────────────────────────────────────────────────┘
```

---

## 3. Project Structure

```
hotel-review-detector/
├── backend/
│   ├── app.py                     # Flask REST API server with /health and /predict
│   ├── hotel_review_model.joblib  # Trained Scikit-learn Pipeline artifact
│   ├── deceptive-opinion.csv      # Ott et al. dataset (1600 reviews)
│   ├── dataset.csv                # Secondary dataset reference
│   ├── train_model.py             # Reproducible training & evaluation script
│   ├── requirements.txt           # Python dependency specifications
│   ├── build_complete_notebook.py # Notebook compilation utility
│   ├── fake_review_detection_basic.ipynb # Exploratory data science notebook
│   └── README.md                  # Dedicated backend documentation
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Header.jsx         # App header, badge, and live API status
│   │   │   ├── Hero.jsx           # Value proposition and ML stats badge
│   │   │   ├── ReviewInputCard.jsx# Textarea, char counter, sample reviews
│   │   │   ├── ResultCard.jsx     # Prediction gauge, probability breakdown
│   │   │   ├── HowItWorks.jsx     # 3-step explanation of the NLP engine
│   │   │   ├── TechnologySection.jsx # Stack badges and architectural breakdown
│   │   │   └── Footer.jsx         # Footer and disclaimers
│   │   ├── api.js                 # Centralized API service & timeout handling
│   │   ├── App.jsx                # Root application component and state
│   │   ├── main.jsx               # React entry point
│   │   └── index.css              # Tailwind directives and custom scrollbars
│   ├── index.html                 # HTML template with Inter typography
│   ├── vite.config.js             # Vite bundler configuration
│   ├── tailwind.config.js         # Tailwind color palette & font extension
│   ├── postcss.config.js          # PostCSS configuration
│   ├── package.json               # Frontend dependencies & scripts
│   ├── .env                       # Local environment configuration
│   └── .env.example               # Environment template for deployments
└── README.md                      # Comprehensive project documentation
```

---

## 4. Prerequisites

- **Python**: Version 3.10+ (tested on Python 3.13)
- **Node.js**: Version 18+ (tested on Node v24.9.0)
- **npm**: Version 9+ (tested on npm 11.6.0)
- **Operating System**: Windows, macOS, or Linux

---

## 5. Installation & Setup

### Step 1: Clone or Navigate to the Workspace
Open PowerShell or Command Prompt:
```powershell
cd c:\Users\avika\OneDrive\Desktop\V2
```

### Step 2: Install Backend Dependencies
```powershell
cd backend
pip install -r requirements.txt
cd ..
```

### Step 3: Install Frontend Dependencies
```powershell
cd frontend
npm install
cd ..
```

---

## 6. How to Start the Application

You need two terminal windows: one for the Flask backend and one for the React frontend.

### Terminal 1 — Start the Backend (Flask)
```powershell
cd c:\Users\avika\OneDrive\Desktop\V2\backend
python app.py
```
> The backend server starts at `http://127.0.0.1:5000`.

### Terminal 2 — Start the Frontend (Vite)
```powershell
cd c:\Users\avika\OneDrive\Desktop\V2\frontend
npm run dev
```
> The frontend server starts at `http://127.0.0.1:5173`. Open this URL in any modern web browser.

---

## 7. API Endpoints

### `GET /`
Verifies API status and lists available endpoints.

**Response:**
```json
{
  "endpoints": {
    "health": "GET /health",
    "predict": "POST /predict",
    "root": "GET /"
  },
  "service": "ReviewGuard Hotel Review Spam Detection API",
  "status": "online",
  "version": "1.0.0"
}
```

### `GET /health`
Returns system health, whether the Scikit-learn model loaded successfully, and active class labels.

**Response:**
```json
{
  "classes": ["deceptive", "truthful"],
  "model_loaded": true,
  "model_type": "Pipeline (TFIDF + CLF)",
  "status": "healthy"
}
```

### `POST /predict`
Analyzes hotel review text for deceptive patterns.

**Request:**
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"review": "We stayed for two nights while attending a conference downtown. Our room on the 14th floor had a good view of the river, and the bed was comfortable."}'
```

**Response (HTTP 200):**
```json
{
  "confidence": 83.06,
  "display_label": "Likely Genuine",
  "prediction": "truthful",
  "probabilities": {
    "deceptive": 16.94,
    "truthful": 83.06
  },
  "review": "We stayed for two nights while attending a conference downtown. Our room on the 14th floor had a good view of the river, and the bed was comfortable."
}
```

**Validation Error Response (HTTP 400):**
```json
{
  "error": "Empty review",
  "message": "The 'review' field cannot be empty or whitespace only."
}
```

---

## 8. Frontend API Configuration

The frontend dynamically points to the backend using Vite environment variables.

In `frontend/.env`:
```env
VITE_API_BASE_URL=http://127.0.0.1:5000
```

To configure for production (e.g., when hosted on a cloud server or container):
1. Copy `frontend/.env.example` to `frontend/.env.production`
2. Update the URL:
   ```env
   VITE_API_BASE_URL=https://api.yourdomain.com
   ```
3. Rebuild the frontend:
   ```powershell
   cd frontend
   npm run build
   ```

---

## 9. Model Evaluation and Retraining

The backend includes a dedicated script `backend/train_model.py`.

### Evaluate Existing Saved Model on Held-Out Test Data (320 reviews)
```powershell
cd backend
python train_model.py --evaluate
```

**Output:**
```
=======================================================
           MODEL TEST EVALUATION RESULTS
=======================================================
Accuracy:  91.88%
Precision: 91.98% (weighted)
Recall:    91.88% (weighted)
F1-Score:  91.87% (weighted)

Detailed Classification Report:
              precision    recall  f1-score   support

   deceptive     0.9408    0.8938    0.9167       160
    truthful     0.8988    0.9437    0.9207       160

    accuracy                         0.9187       320
   macro avg     0.9198    0.9187    0.9187       320
weighted avg     0.9198    0.9187    0.9187       320

Confusion Matrix:
               Pred Deceptive   Pred Truthful
True Deceptive       143             17
True Truthful        9               151
=======================================================
```

### Force Retraining and Model Update
```powershell
cd backend
python train_model.py --force
```

---

## 10. Known Limitations & ML Considerations

1. **Corpus Scope**: The model was trained on the Ott et al. benchmark dataset of 20 luxury Chicago hotels. Review styles specific to distinct geographies, motels, or non-English reviews may exhibit reduced accuracy.
2. **Probabilistic Nature**: The model outputs calibrated probabilities, not definitive proof of fraud. Genuine reviews written with intense enthusiasm can sometimes trigger deceptive classifications, while sophisticated deceptive reviews may mimic authentic phrasing.
3. **Contextual Metadata**: In production environments, textual NLP signals should be augmented with account age, IP telemetry, device fingerprints, and temporal posting velocity.

---

## 11. Deployment Considerations

- **WSGI Production Server**: For production deployment, replace `app.run()` with a production WSGI server such as `gunicorn` (Linux/Docker) or `waitress` (Windows):
  ```powershell
  pip install waitress
  waitress-serve --host=0.0.0.0 --port=5000 backend.app:app
  ```
- **CORS Configuration**: Set the `CORS_ORIGINS` environment variable in production to your frontend domain:
  ```powershell
  $env:CORS_ORIGINS = "https://reviewguard.yourdomain.com"
  ```
- **Static Frontend Serving**: Serve the `frontend/dist/` build artifacts via Nginx, Caddy, Vercel, Netlify, or Cloudflare Pages.
