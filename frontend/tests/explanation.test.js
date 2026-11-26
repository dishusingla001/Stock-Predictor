import test from 'node:test';
import assert from 'node:assert/strict';
import { contributionLabel, featureValue, sentimentExplanation } from '../src/explanation-format.js';

test('contributions use percentage points and preserve small-effect direction', () => {
  assert.equal(contributionLabel(0.01), '+1.00 pp');
  assert.equal(contributionLabel(-0.01), '-1.00 pp');
  assert.equal(contributionLabel(0), '0.00 pp');
  assert.equal(contributionLabel(0.000001), '<0.01 pp higher');
  assert.equal(contributionLabel(-0.000001), '<0.01 pp lower');
  assert.equal(contributionLabel(NaN), 'Unavailable');
  assert.equal(featureValue(2, 'percent'), '2%');
  assert.match(featureValue(1000, 'shares'), /1,000 shares/);
});

test('sentiment explanations respect inclusive thresholds and never turn scores into probabilities', () => {
  assert.match(sentimentExplanation(0.05), /label is positive/);
  assert.match(sentimentExplanation(-0.05), /label is negative/);
  assert.match(sentimentExplanation(0.0499), /label is neutral/);
  assert.match(sentimentExplanation(-0.0499), /label is neutral/);
  assert.match(sentimentExplanation(0), /label is neutral/);
  assert.match(sentimentExplanation(0.7), /\+0.7000/);
  assert.match(sentimentExplanation(undefined), /score is unavailable/);
});
