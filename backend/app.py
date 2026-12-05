"""
Hotel Review Spam Detection Backend API
---------------------------------------
Flask application serving the Scikit-learn hotel review spam detection pipeline.
Provides endpoints for health checking and review authenticity prediction.
"""

import os
import sys
import logging
from typing import Dict, Any, Tuple
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("ReviewGuardAPI")

app = Flask(__name__)

# Configure CORS
# In production, set CORS_ORIGINS to specific domains (e.g., "https://myfrontend.com,http://localhost:5173")
cors_origins_env = os.environ.get("CORS_ORIGINS", "*")
if cors_origins_env == "*":
    CORS(app, resources={r"/*": {"origins": "*"}})
else:
    allowed_origins = [origin.strip() for origin in cors_origins_env.split(",") if origin.strip()]
    CORS(app, resources={r"/*": {"origins": allowed_origins}})

# Path to the serialized model pipeline
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hotel_review_model.joblib")
MAX_REVIEW_LENGTH = 10000

# Global model container
model = None
model_load_error = None

# Label display mapping
DISPLAY_LABELS = {
    "deceptive": "Potentially Deceptive",
    "truthful": "Likely Genuine"
}


def load_model():
    """Load the trained machine learning pipeline once at startup."""
    global model, model_load_error
    try:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at expected location.")
        model = joblib.load(MODEL_PATH)
        logger.info(f"Model successfully loaded from {os.path.basename(MODEL_PATH)}")
        logger.info(f"Loaded model classes: {getattr(model, 'classes_', 'Unknown')}")
    except Exception as exc:
        model_load_error = str(exc)
        logger.error(f"Failed to load model pipeline: {exc}", exc_info=True)


# Load model on module import / startup
load_model()


@app.route("/", methods=["GET"])
def index():
    """Root endpoint confirming API availability."""
    return jsonify({
        "status": "online",
        "service": "ReviewGuard Hotel Review Spam Detection API",
        "version": "1.0.0",
        "endpoints": {
            "root": "GET /",
            "health": "GET /health",
            "predict": "POST /predict"
        }
    }), 200


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint reporting API and model readiness."""
    if model is None:
        return jsonify({
            "status": "degraded",
            "model_loaded": False,
            "error": "Model pipeline is not loaded. Please verify the model file.",
            "classes": [],
            "model_type": None
        }), 503

    classes_list = [str(c) for c in getattr(model, "classes_", [])]
    model_type = "Pipeline (TfidfVectorizer + LogisticRegression)"
    if hasattr(model, "steps"):
        step_names = " + ".join([step[0].upper() for step in model.steps])
        model_type = f"Pipeline ({step_names})"

    return jsonify({
        "status": "healthy",
        "model_loaded": True,
        "classes": classes_list,
        "model_type": model_type
    }), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Analyze review text to detect potentially deceptive hotel reviews.
    
    Expected JSON:
    {
        "review": "The hotel room was clean and comfortable."
    }
    """
    # Verify model is available
    if model is None:
        logger.error("Predict endpoint called but model is not available.")
        return jsonify({
            "error": "Model unavailable",
            "message": "The prediction model could not be loaded on the server. Please contact support or retry later."
        }), 503

    # Parse and validate JSON body
    if not request.is_json:
        return jsonify({
            "error": "Invalid content type",
            "message": "Request payload must be formatted as JSON with Content-Type: application/json."
        }), 400

    try:
        data = request.get_json(silent=False)
    except Exception as e:
        return jsonify({
            "error": "Invalid JSON",
            "message": "Failed to parse JSON body. Ensure the request payload is valid JSON."
        }), 400

    if not isinstance(data, dict):
        return jsonify({
            "error": "Invalid format",
            "message": "Request body must be a JSON object containing a 'review' field."
        }), 400

    if "review" not in data:
        return jsonify({
            "error": "Missing field",
            "message": "The 'review' field is required in the request payload."
        }), 400

    raw_review = data["review"]

    # Validate review type and content
    if not isinstance(raw_review, str):
        return jsonify({
            "error": "Invalid review type",
            "message": "The 'review' field must be a text string."
        }), 400

    review_text = raw_review.strip()
    if not review_text:
        return jsonify({
            "error": "Empty review",
            "message": "The 'review' field cannot be empty or whitespace only."
        }), 400

    if len(raw_review) > MAX_REVIEW_LENGTH:
        return jsonify({
            "error": "Review too long",
            "message": f"Review exceeds maximum allowed length of {MAX_REVIEW_LENGTH:,} characters (received {len(raw_review):,} characters)."
        }), 400

    # Run inference
    try:
        # Pipeline expects an iterable of review strings
        prediction = model.predict([review_text])[0]
        prediction_str = str(prediction)

        # Calculate class probabilities
        probabilities_array = model.predict_proba([review_text])[0]
        classes = [str(c) for c in model.classes_]

        # Convert probabilities into percentage floats rounded to 2 decimal places
        # Ensure finite floats in [0, 100]
        probabilities_dict = {}
        for class_name, prob in zip(classes, probabilities_array):
            prob_percent = round(float(prob) * 100.0, 2)
            prob_percent = max(0.0, min(100.0, prob_percent))
            probabilities_dict[class_name] = prob_percent

        # Confidence is the probability of the predicted class
        confidence = probabilities_dict.get(
            prediction_str,
            round(float(np.max(probabilities_array)) * 100.0, 2)
        )

        display_label = DISPLAY_LABELS.get(prediction_str, prediction_str.capitalize())

        response_payload = {
            "prediction": prediction_str,
            "display_label": display_label,
            "confidence": confidence,
            "probabilities": probabilities_dict,
            "review": raw_review
        }

        logger.info(
            f"Prediction completed: '{prediction_str}' (confidence: {confidence}%) "
            f"for text length {len(raw_review)}"
        )
        return jsonify(response_payload), 200

    except Exception as exc:
        # Log detailed trace internally without leaking server internals to the client
        logger.error(f"Inference error during review prediction: {exc}", exc_info=True)
        return jsonify({
            "error": "Prediction failed",
            "message": "An internal error occurred while processing the review. Please try again."
        }), 500


@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "error": "Not Found",
        "message": "The requested resource was not found on this server."
    }), 404


@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({
        "error": "Method Not Allowed",
        "message": "The HTTP method is not allowed for this endpoint."
    }), 405


@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        "error": "Internal Server Error",
        "message": "An unexpected server error occurred."
    }), 500


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", 5000))
    # Never enable debug=True in production
    debug_mode = os.environ.get("FLASK_DEBUG", "0").lower() in ("1", "true")
    
    logger.info(f"Starting ReviewGuard backend API server on http://{host}:{port}")
    app.run(host=host, port=port, debug=debug_mode)
