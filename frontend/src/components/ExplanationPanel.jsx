import { useEffect, useState } from 'react';
import Icon from './Icon.jsx';
import { loadExplanation } from '../api.js';
import { contributionLabel, featureValue } from '../explanation-format.js';
import { dateLabel, percent } from '../format.js';

export default function ExplanationPanel({ prediction }) {
  const [state, setState] = useState({ loading: true, data: null, error: null });
  const [version, setVersion] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setState({ loading: true, data: null, error: null });
    loadExplanation(prediction.symbol, controller.signal).then(data => {
      if (controller.signal.aborted) return;
      if (data.symbol !== prediction.symbol || data.model_id !== prediction.model_id ||
          data.data_date !== prediction.data_date || Math.abs(data.up_probability - prediction.up_probability) > 1e-6) {
        throw new Error('The explanation does not match this forecast. Refresh the view to load matching data.');
      }
      setState({ loading: false, data, error: null });
    }).catch(error => {
      if (!controller.signal.aborted) setState({ loading: false, data: null, error: error.message });
    });
    return () => controller.abort();
  }, [prediction.symbol, prediction.model_id, prediction.data_date, prediction.up_probability, version]);
  const { data, error, loading } = state;
  const largest = Math.max(...(data?.features.map(row => Math.abs(row.contribution_to_up_probability)) || [0]), 1e-12);
  return <section id="explanation" className="card explanation-card" aria-labelledby="explanation-title" aria-busy={loading}>
    <div className="card-heading explanation-heading"><div><span className="eyebrow">UNDERSTAND THE FORECAST</span><h2 id="explanation-title">Why this forecast?</h2><p>How {prediction.symbol}'s saved model responds to its latest inputs.</p></div><span className="quiet-tag">{dateLabel(prediction.data_date)}</span></div>
    {loading ? <div className="news-state" role="status">Calculating model contributions...</div>
      : error ? <div className="news-state" role="alert"><strong>Explanation unavailable</strong><p>{error}</p><button type="button" className="button button-secondary" onClick={() => setVersion(value => value + 1)}>Retry explanation</button></div>
      : data && <>
        <div className="explanation-metrics">
          <div><span>Reference P(UP)</span><strong data-testid="reference-probability">{percent(data.reference_probability)}</strong><small>Historical median inputs</small></div>
          <div><span>All input contributions</span><strong data-testid="contribution-total">{contributionLabel(data.contribution_sum)}</strong><small>Change relative to the reference</small></div>
          <div><span>Latest P(UP)</span><strong data-testid="explanation-probability">{percent(data.up_probability)}</strong><small>{data.model}</small></div>
        </div>
        <p className="explanation-decision" data-testid="decision-explanation">The saved rule selects UP when P(UP) is at least {percent(data.decision_threshold)}; otherwise it selects DOWN. The current forecast is <strong>{data.direction}</strong>. Values shown are rounded; the rule uses full precision.</p>
        <div className="contribution-intro"><h3>Inputs that moved this forecast</h3><p>Ranked by effect on P(UP), relative to the reference. Positive effects raise P(UP); negative effects lower it.</p></div>
        <ul className="contribution-list">{data.features.map(row => {
          const amount = row.contribution_to_up_probability;
          const width = Math.abs(amount) / largest * 50;
          return <li key={row.feature} className="contribution-row" data-testid="feature-contribution">
            <div className="contribution-label"><strong>{row.feature}</strong><span>{featureValue(row.value, row.unit)} <small>Reference: {featureValue(row.reference_value, row.unit)}</small></span></div>
            <div className="contribution-effect"><div className="contribution-track" role="img" aria-label={row.feature + ': ' + contributionLabel(amount) + ' relative to the reference'}><span className={amount < 0 ? 'contribution-negative' : 'contribution-positive'} style={{ width: width + '%', left: (amount < 0 ? 50 - width : 50) + '%' }}/></div><strong>{contributionLabel(amount)}</strong></div>
            <details className="indicator-help"><summary>What does {row.feature} mean?</summary><p><strong>{row.title}.</strong> {row.description}</p></details>
          </li>;
        })}</ul>
        <details className="explanation-method"><summary>How are these contributions calculated?</summary>
          <p>The model starts with one reference input: the median of each indicator in the loaded history from {dateLabel(data.reference_start)} to {dateLabel(data.reference_end)} ({data.reference_rows.toLocaleString('en-IN')} complete rows, ending on or before its saved training cutoff).</p>
          <p>Exact Shapley values average each input's effect across every combination of reference and latest inputs. The reference P(UP) plus all contributions equals the latest P(UP), before rounding. A contribution of +1 percentage point changes 50% to 51%, for example.</p>
          <p>The reference is a synthetic combination, not an observed trading day or the historical accuracy baseline. Correlated indicators can create unrealistic combinations. These values describe the model relative to this reference; they do not establish what causes a stock price to move. No news inputs are used.</p>
        </details>
      </>}
    <details className="reading-guide"><summary><Icon name="info" size={15}/>Probability, accuracy or sentiment?</summary><dl>
      <div><dt>Forecast probability</dt><dd>The active model's output for UP or DOWN over five trading sessions. It is not a measured chance of being correct.</dd></div>
      <div><dt>Historical accuracy</dt><dd>The fraction of correct predictions in the dated historical evaluation shown below. It does not verify the latest forecast.</dd></div>
      <div><dt>News sentiment</dt><dd>The tone of an English headline. Its score runs from -1 to +1 and is not a stock forecast or probability.</dd></div>
      <div><dt>Input contribution</dt><dd>A change in P(UP) relative to the stated reference, measured in percentage points. It is not model accuracy or a trading recommendation.</dd></div>
    </dl></details>
  </section>;
}
