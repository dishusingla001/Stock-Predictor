import { money, number } from './format.js';

export function featureValue(value, unit) {
  if (!Number.isFinite(value)) return 'Unavailable';
  if (unit === 'INR') return money(value);
  if (unit === 'shares') return new Intl.NumberFormat('en-IN', { maximumFractionDigits: 0 }).format(value) + ' shares';
  if (unit === 'percent') return number(value) + '%';
  return number(value);
}
export function contributionLabel(value) {
  if (!Number.isFinite(value)) return 'Unavailable';
  if (Math.abs(value) < 1e-12) return '0.00 pp';
  if (Math.abs(value * 100) < 0.005) return '<0.01 pp ' + (value > 0 ? 'higher' : 'lower');
  return (value > 0 ? '+' : '-') + Math.abs(value * 100).toFixed(2) + ' pp';
}
export function sentimentExplanation(score) {
  if (!Number.isFinite(score)) return 'The headline score is unavailable. Its label cannot be explained from the available data.';
  const formatted = (score > 0 ? '+' : '') + score.toFixed(4);
  const reason = score >= 0.05 ? 'at or above +0.05, so the label is positive'
    : score <= -0.05 ? 'at or below -0.05, so the label is negative'
    : 'between -0.05 and +0.05, so the label is neutral';
  return 'VADER gives this headline a score of ' + formatted + ', ' + reason + '. The score reflects headline wording and rules for context such as negation; it is not a probability or a prediction of the stock price.';
}
