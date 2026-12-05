/**
 * Centralized API service for ReviewGuard.
 * Communicates with the Flask Machine Learning backend.
 */

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:5000').replace(/\/+$/, '');

const REQUEST_TIMEOUT_MS = 15000;

/**
 * Helper to execute fetch requests with configurable timeout.
 */
async function fetchWithTimeout(url, options = {}) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const response = await fetch(url, {
      ...options,
      signal: controller.signal,
    });
    return response;
  } catch (error) {
    if (error.name === 'AbortError') {
      throw new Error(`Request timed out after ${REQUEST_TIMEOUT_MS / 1000} seconds. Please verify the backend server is responding.`);
    }
    // Network errors (backend not running, CORS issues, etc.)
    throw new Error(`Unable to connect to the prediction server at ${API_BASE_URL}. Ensure the Flask backend is running.`);
  } finally {
    clearTimeout(timeoutId);
  }
}

/**
 * Check backend system health and loaded model status.
 */
export async function getBackendHealth() {
  try {
    const response = await fetchWithTimeout(`${API_BASE_URL}/health`, {
      method: 'GET',
      headers: { 'Accept': 'application/json' },
    });

    const data = await response.json();
    if (!response.ok) {
      return {
        online: false,
        error: data.message || `Server returned status ${response.status}`,
      };
    }

    return {
      online: true,
      status: data.status,
      modelLoaded: data.model_loaded,
      classes: data.classes || [],
      modelType: data.model_type || 'Scikit-learn Pipeline',
    };
  } catch (err) {
    return {
      online: false,
      error: err.message,
    };
  }
}

/**
 * Submit review text to the ML prediction endpoint.
 * @param {string} review - The text of the hotel review.
 * @returns {Promise<Object>} The prediction payload with class and probabilities.
 */
export async function predictReview(review) {
  if (typeof review !== 'string' || !review.trim()) {
    throw new Error('Please enter a review before requesting analysis.');
  }

  const response = await fetchWithTimeout(`${API_BASE_URL}/predict`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Accept': 'application/json',
    },
    body: JSON.stringify({ review: review.trim() }),
  });

  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error(`Received unexpected non-JSON response from server (Status ${response.status}).`);
  }

  if (!response.ok) {
    const message = data.message || data.error || `Server error (${response.status})`;
    const error = new Error(message);
    error.status = response.status;
    error.payload = data;
    throw error;
  }

  return data;
}

export { API_BASE_URL };
