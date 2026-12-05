import React, { useState } from 'react';
import Header from './components/Header';
import ReviewInputCard from './components/ReviewInputCard';
import ResultCard from './components/ResultCard';
import Footer from './components/Footer';
import { predictReview } from './api';

export default function App() {
  const [reviewText, setReviewText] = useState('');
  const [predictionResult, setPredictionResult] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [apiError, setApiError] = useState(null);
  const [validationError, setValidationError] = useState(null);

  const handleAnalyze = async () => {
    const trimmed = reviewText.trim();
    if (!trimmed) {
      setValidationError('Please enter a review.');
      return;
    }

    setValidationError(null);
    setApiError(null);
    setIsLoading(true);
    setPredictionResult(null);

    try {
      const data = await predictReview(trimmed);
      setPredictionResult(data);
    } catch (err) {
      setApiError(err.message || 'Error communicating with the server.');
    } finally {
      setIsLoading(false);
    }
  };

  const handleClear = () => {
    setReviewText('');
    setPredictionResult(null);
    setApiError(null);
    setValidationError(null);
    setIsLoading(false);
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      <Header />

      <main className="flex-1 flex flex-col justify-center max-w-2xl w-full mx-auto px-4 py-8">
        <ReviewInputCard
          reviewText={reviewText}
          setReviewText={setReviewText}
          onAnalyze={handleAnalyze}
          onClear={handleClear}
          isLoading={isLoading}
          validationError={validationError}
          setValidationError={setValidationError}
        />

        {apiError && (
          <div className="mt-4 p-3 rounded-lg bg-rose-50 border border-rose-200 text-rose-700 text-sm">
            {apiError}
          </div>
        )}

        <ResultCard result={predictionResult} />
      </main>

      <Footer />
    </div>
  );
}
