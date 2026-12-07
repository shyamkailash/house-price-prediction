import { Building2, Calculator, CheckCircle2, Home, AlertCircle } from "lucide-react";

export default function Navbar({ activePage, onNavigate, backendHealthy }) {
  return (
    <header className="navbar">
      <div className="container navbar-inner">
        <button
          type="button"
          className="brand"
          onClick={() => onNavigate("landing")}
          aria-label="Go to Home"
        >
          <Building2 size={24} className="brand-icon" />
          <span>House Price Prediction System</span>
        </button>

        <nav className="nav-links" aria-label="Main navigation">
          <button
            type="button"
            className={`nav-btn ${activePage === "landing" ? "active" : ""}`}
            onClick={() => onNavigate("landing")}
          >
            <Home size={16} />
            <span>Home</span>
          </button>
          <button
            type="button"
            className={`nav-btn ${activePage === "predictor" ? "active" : ""}`}
            onClick={() => onNavigate("predictor")}
          >
            <Calculator size={16} />
            <span>Estimate Price</span>
          </button>
          <span
            className={`status-pill ${backendHealthy === true ? "online" : backendHealthy === false ? "offline" : "checking"}`}
            title="FastAPI Backend Status"
          >
            {backendHealthy === true ? (
              <>
                <CheckCircle2 size={14} /> API Online
              </>
            ) : backendHealthy === false ? (
              <>
                <AlertCircle size={14} /> API Offline
              </>
            ) : (
              "Checking API..."
            )}
          </span>
        </nav>
      </div>
    </header>
  );
}
