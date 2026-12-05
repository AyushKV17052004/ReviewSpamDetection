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


- **Static Frontend Serving**: Serve the `frontend/dist/` build artifacts via Nginx, Caddy, Vercel, Netlify, or Cloudflare Pages.
