import React from 'react';
import { AlertTriangle, CheckCircle } from 'lucide-react';

export default function ResultCard({ result }) {
  if (!result) return null;

  const isDeceptive = result.prediction === 'deceptive';

  return (
    <div
      className={`mt-4 p-4 rounded-xl border flex items-center space-x-3 text-base font-medium ${
        isDeceptive
          ? 'bg-rose-50 border-rose-200 text-rose-800'
          : 'bg-emerald-50 border-emerald-200 text-emerald-800'
      }`}
    >
      {isDeceptive ? (
        <AlertTriangle className="w-5 h-5 shrink-0 text-rose-600" />
      ) : (
        <CheckCircle className="w-5 h-5 shrink-0 text-emerald-600" />
      )}
      <span>
        {isDeceptive
          ? 'It appears to be spam/fake Review'
          : 'It appears to be genuine review'}
      </span>
    </div>
  );
}
