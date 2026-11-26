import { test, expect } from '@playwright/test';
test.beforeEach(async ({ page }) => {
  await page.route('**/api/v1/stocks/*/news', route => route.fulfill({
    contentType: 'application/json', body: JSON.stringify({
      symbol: 'RELIANCE', fetched_at: '2026-11-14T10:00:00Z', is_cached: false, is_stale: false,
      articles: [{ id: 'example', title: 'Reliance Industries reports excellent growth', source: 'Example News',
        url: 'https://example.com/news', published_at: '2026-11-14T09:00:00Z', sentiment: 'positive', sentiment_score: 0.7 }],
      sentiment_counts: { positive: 1, neutral: 0, negative: 0 },
    }),
  }));
});

test('real attribution reconstructs the forecast and indicators have meaningful definitions', async ({ page, request }) => {
  const response = await request.get('/api/v1/stocks/RELIANCE/explanation');
  expect(response.ok()).toBe(true);
  const actual = await response.json();
  expect(actual.reference_probability + actual.features.reduce((total, row) => total + row.contribution_to_up_probability, 0)).toBeCloseTo(actual.up_probability, 7);
  await page.goto('/');
  const panel = page.getByRole('region', { name: 'Why this forecast?' });
  await expect(panel.getByTestId('explanation-probability')).toHaveText((actual.up_probability * 100).toFixed(2) + '%');
  await expect(panel.getByTestId('feature-contribution')).toHaveCount(7);
  await panel.getByText('What does ATR mean?', { exact: true }).click();
  await expect(panel.getByText('It measures movement size, not UP or DOWN direction.', { exact: false })).toBeVisible();
  await panel.getByText('How are these contributions calculated?', { exact: true }).click();
  await expect(panel.getByText('Correlated indicators can create unrealistic combinations.', { exact: false })).toBeVisible();
  await panel.getByText('Probability, accuracy or sentiment?', { exact: true }).click();
  await expect(panel.getByText('The fraction of correct predictions', { exact: false })).toBeVisible();
  await panel.screenshot({ path: 'test-results/explanation-desktop.png' });
});

test('all five stocks show explanations from their matching saved models', async ({ page, request }) => {
  await page.goto('/');
  for (const symbol of ['RELIANCE', 'TCS', 'HDFCBANK', 'INFY', 'ICICIBANK']) {
    const actual = await (await request.get('/api/v1/stocks/' + symbol + '/prediction')).json();
    await page.getByRole('combobox', { name: 'Select stock' }).selectOption(symbol);
    const panel = page.getByRole('region', { name: 'Why this forecast?' });
    await expect(panel.getByText("How " + symbol + "'s saved model", { exact: false })).toBeVisible();
    await expect(panel.getByTestId('explanation-probability')).toHaveText((actual.up_probability * 100).toFixed(2) + '%');
    await expect(panel.getByTestId('decision-explanation')).toContainText(actual.direction);
  }
});

test('an explanation outage can retry without hiding the current forecast', async ({ page }) => {
  await page.route('**/api/v1/stocks/RELIANCE/explanation', route => route.fulfill({ status: 503, contentType: 'application/json', body: '{"detail":"Explanation temporarily unavailable."}' }));
  await page.goto('/');
  const panel = page.getByRole('region', { name: 'Why this forecast?' });
  await expect(panel.getByText('Explanation unavailable', { exact: true })).toBeVisible();
  await expect(page.getByTestId('forecast-direction')).toBeVisible();
  await page.unroute('**/api/v1/stocks/RELIANCE/explanation');
  await panel.getByRole('button', { name: 'Retry explanation', exact: true }).click();
  await expect(panel.getByTestId('feature-contribution')).toHaveCount(7);
});

test('mismatched model identity never presents an explanation as current', async ({ page, request }) => {
  const actual = await (await request.get('/api/v1/stocks/RELIANCE/explanation')).json();
  await page.route('**/api/v1/stocks/RELIANCE/explanation', route => route.fulfill({ contentType: 'application/json', body: JSON.stringify({ ...actual, model_id: 'old-model' }) }));
  await page.goto('/');
  await expect(page.getByText('The explanation does not match this forecast.', { exact: false })).toBeVisible();
  await expect(page.getByTestId('feature-contribution')).toHaveCount(0);
  await expect(page.getByTestId('forecast-direction')).toBeVisible();
});

test('obsolete explanation responses cannot replace the selected stock', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByTestId('feature-contribution')).toHaveCount(7);
  let started, release;
  const pending = new Promise(resolve => { started = resolve; });
  const blocked = new Promise(resolve => { release = resolve; });
  await page.route('**/api/v1/stocks/TCS/explanation', async route => {
    started(); await blocked; await route.continue().catch(() => {});
  });
  await page.getByTestId('watchlist-TCS').click();
  await pending;
  await expect(page.getByText('Calculating model contributions...', { exact: true })).toBeVisible();
  await expect(page.getByTestId('feature-contribution')).toHaveCount(0);
  await page.getByTestId('watchlist-INFY').click();
  await expect(page.getByText("How INFY's saved model", { exact: false })).toBeVisible();
  await expect(page.getByTestId('feature-contribution')).toHaveCount(7);
  release();
  await expect(page.getByText("How TCS's saved model", { exact: false })).toHaveCount(0);
});

test('news labels explain their scores and mobile contributions stay within the page', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');
  const panel = page.getByRole('region', { name: 'Why this forecast?' });
  await expect(panel.getByTestId('feature-contribution')).toHaveCount(7);
  const news = page.getByRole('region', { name: 'News & sentiment' });
  await news.getByText('Why this label?', { exact: true }).click();
  await expect(news.getByText("VADER gives this headline a score of +0.7000", { exact: false })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  await panel.screenshot({ path: 'test-results/explanation-mobile.png' });
});
