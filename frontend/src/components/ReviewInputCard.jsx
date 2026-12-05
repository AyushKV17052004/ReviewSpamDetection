import React from 'react';

export default function ReviewInputCard({
  reviewText,
  setReviewText,
  onAnalyze,
  onClear,
  isLoading,
  validationError,
  setValidationError,
}) {
  const isEmpty = reviewText.trim().length === 0;

  const handleKeyDown = (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      if (!isEmpty && !isLoading) {
        onAnalyze();
      }
    }
  };

  const handleChange = (e) => {
    setReviewText(e.target.value);
    if (validationError) {
      setValidationError(null);
    }
  };

  return (
    <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-4 sm:p-5">
      <textarea
        rows={6}
        value={reviewText}
        onChange={handleChange}
        onKeyDown={handleKeyDown}
        placeholder="Enter hotel review text here..."
        disabled={isLoading}
        className="w-full p-3.5 rounded-lg border border-slate-300 focus:border-purple-600 focus:ring-2 focus:ring-purple-100 text-slate-800 text-base placeholder:text-slate-400 focus:outline-none resize-y"
      />

      {validationError && (
        <p className="mt-2 text-sm text-rose-600 font-medium">{validationError}</p>
      )}

      <div className="mt-4 flex items-center justify-end space-x-3">
        <button
          type="button"
          onClick={onClear}
          disabled={isLoading || !reviewText}
          className="px-4 py-2 rounded-lg border border-slate-300 text-slate-700 text-sm font-medium hover:bg-slate-50 disabled:opacity-40 transition-colors"
        >
          Clear
        </button>
        <button
          type="button"
          onClick={onAnalyze}
          disabled={isLoading || isEmpty}
          className="px-5 py-2 rounded-lg bg-purple-600 text-white text-sm font-medium hover:bg-purple-700 disabled:opacity-50 transition-colors shadow-sm"
        >
          {isLoading ? 'Analyzing...' : 'Analyze'}
        </button>
      </div>
    </div>
  );
}
