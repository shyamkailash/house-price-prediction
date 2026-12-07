import { AlertTriangle, DollarSign, Loader2, Sparkles } from "lucide-react";

const USD_TO_INR_RATE = 83;

function formatINR(amountInInr) {
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(amountInInr);
}

function formatUSD(amountInUsd) {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 2,
  }).format(amountInUsd);
}

export default function PredictionResult({ result, submittedPayload, isLoading, error }) {
  if (isLoading) {
    return (
      <aside className="card result-card state-box" aria-live="polite">
        <Loader2 size={32} className="spin-icon" />
        <h3>Calculating Valuation...</h3>
        <p className="muted-text">Running ExtraTreesRegressor pipeline on 85 features.</p>
      </aside>
    );
  }

  if (error) {
    return (
      <aside className="card result-card error-box" role="alert">
        <AlertTriangle size={28} />
        <div>
          <h3>Prediction Failed</h3>
          <p>{error}</p>
        </div>
      </aside>
    );
  }

  if (!result) {
    return (
      <aside className="card result-card placeholder-box">
        <DollarSign size={32} className="accent-icon" />
        <h3>Ready for Valuation</h3>
        <p className="muted-text">
          Enter property details on the left and click <strong>Estimate House Price</strong> to generate a USD prediction.
        </p>
      </aside>
    );
  }

  const usdPrice = Number(result.predicted_price);
  const inrApprox = usdPrice * USD_TO_INR_RATE;
  const eng = result.engineered_features;

  return (
    <aside className="card result-card" aria-live="polite">
      <div className="result-badge">
        <Sparkles size={14} />
        <span>{result.model_name} Model Estimate</span>
      </div>

      <div className="price-display">
        <span className="price-label">Estimated Sale Price (USD)</span>
        <div className="price-value">{formatUSD(usdPrice)}</div>
        <div className="price-subtext">
          Approximate INR equivalent (illustrative 1 USD = ₹{USD_TO_INR_RATE}):{" "}
          <strong>{formatINR(inrApprox)}</strong> — not an Indian market valuation.
        </div>
      </div>

      <div className="result-section">
        <h4>Computed Engineered Features</h4>
        <div className="metrics-mini-grid">
          <div className="mini-stat">
            <span>Total SF</span>
            <strong>{eng.total_sf.toLocaleString()} sq. ft.</strong>
          </div>
          <div className="mini-stat">
            <span>Total Bathrooms</span>
            <strong>{eng.total_bathrooms}</strong>
          </div>
          <div className="mini-stat">
            <span>Total Porch SF</span>
            <strong>{eng.total_porch_sf.toLocaleString()} sq. ft.</strong>
          </div>
          <div className="mini-stat">
            <span>House Age</span>
            <strong>{eng.house_age} yrs</strong>
          </div>
          <div className="mini-stat">
            <span>Years Since Remodel</span>
            <strong>{eng.years_since_remodel} yrs</strong>
          </div>
          <div className="mini-stat">
            <span>Has Garage</span>
            <strong>{eng.has_garage === 1 ? "Yes (1)" : "No (0)"}</strong>
          </div>
        </div>
      </div>

      {submittedPayload && (
        <div className="result-section">
          <h4>Submitted Property Summary</h4>
          <dl className="summary-list">
            <div><dt>Neighborhood</dt><dd>{submittedPayload.Neighborhood}</dd></div>
            <div><dt>Living Area</dt><dd>{submittedPayload["Gr Liv Area"].toLocaleString()} sq. ft.</dd></div>
            <div><dt>Basement Area</dt><dd>{submittedPayload["Total Bsmt SF"].toLocaleString()} sq. ft.</dd></div>
            <div><dt>Overall Quality</dt><dd>{submittedPayload["Overall Qual"]} / 10</dd></div>
            <div><dt>Year Built / Sold</dt><dd>{submittedPayload["Year Built"]} / {submittedPayload["Yr Sold"]}</dd></div>
            <div><dt>Garage</dt><dd>{submittedPayload["Garage Cars"]} cars ({submittedPayload["Garage Area"]} sq. ft.)</dd></div>
          </dl>
        </div>
      )}
    </aside>
  );
}
