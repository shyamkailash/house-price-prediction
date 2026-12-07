import { ArrowRight, BarChart3, CheckCircle2, Layers, ShieldCheck } from "lucide-react";

export default function LandingPage({ onStartPrediction, modelInfo }) {
  const r2Score = modelInfo?.metrics?.R2 ? (modelInfo.metrics.R2 * 100).toFixed(2) + "%" : "—";
  const rmseUsd = modelInfo?.metrics?.RMSE
    ? "$" + Math.round(modelInfo.metrics.RMSE).toLocaleString("en-US")
    : "—";

  return (
    <main className="container landing-page">
      <section className="hero-card">
        <div className="hero-badge">Ames Housing ML Valuation Platform</div>
        <h1>House Price Prediction System</h1>
        <p className="hero-subtitle">
          Estimate residential property values instantly using an optimized{" "}
          <strong>ExtraTreesRegressor</strong> machine learning pipeline trained on{" "}
          <strong>2,344</strong> training records (80% split) from the{" "}
          <strong>2,930-record</strong> Ames Housing dataset across{" "}
          <strong>85</strong> engineered and raw property features.
        </p>

        <div className="hero-actions">
          <button type="button" className="btn-primary cta-btn" onClick={onStartPrediction}>
            <span>Estimate House Price</span>
            <ArrowRight size={18} />
          </button>
        </div>

        <div className="hero-stats">
          <div className="stat-box">
            <span className="stat-label">Model Algorithm</span>
            <strong className="stat-value">{modelInfo?.estimator_type || "ExtraTreesRegressor"}</strong>
          </div>
          <div className="stat-box">
            <span className="stat-label">R² Score</span>
            <strong className="stat-value">{r2Score}</strong>
          </div>
          <div className="stat-box">
            <span className="stat-label">Dataset / Training Rows</span>
            <strong className="stat-value">
              2,930 Total / {modelInfo?.training_rows?.toLocaleString("en-US") || "2,344"} Train
            </strong>
          </div>
          <div className="stat-box">
            <span className="stat-label">Input Features</span>
            <strong className="stat-value">{modelInfo?.expected_feature_count || 85} Features</strong>
          </div>
        </div>
      </section>

      <section className="features-grid" aria-label="System capabilities">
        <article className="card feature-card">
          <Layers size={24} className="accent-icon" />
          <h3>Automated Feature Engineering</h3>
          <p>
            Automatically computes Total SF, Total Bathrooms, Total Porch SF, House Age,
            Years Since Remodel, and Garage indicators from your raw property inputs.
          </p>
        </article>

        <article className="card feature-card">
          <BarChart3 size={24} className="accent-icon" />
          <h3>5-Fold Cross-Validation</h3>
          <p>
            Selected via 5-fold cross-validation over regularized linear and ensemble models
            (holdout RMSE: {rmseUsd}), preserving zero data leakage through an integrated
            Scikit-learn pipeline.
          </p>
        </article>

        <article className="card feature-card">
          <ShieldCheck size={24} className="accent-icon" />
          <h3>Validated FastAPI Inference</h3>
          <p>
            Strict Pydantic schema validation ensures every numerical range and categorical
            value matches the trained pipeline before generating an estimate.
          </p>
        </article>
      </section>

      <section className="disclaimer-banner">
        <CheckCircle2 size={18} />
        <span>
          Experimental ML valuation tool trained on Ames, Iowa housing sales (2006–2010).
          Not a certified commercial or financial appraisal.
        </span>
      </section>
    </main>
  );
}
