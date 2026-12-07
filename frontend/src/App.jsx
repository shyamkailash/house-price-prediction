import { useEffect, useState } from "react";
import Navbar from "./components/Navbar";
import LandingPage from "./pages/LandingPage";
import PredictorPage from "./pages/PredictorPage";
import { checkHealth, getModelInfo } from "./services/api";

export default function App() {
  const [activePage, setActivePage] = useState("landing");
  const [backendHealthy, setBackendHealthy] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);

  useEffect(() => {
    let mounted = true;
    async function fetchBackendStatus() {
      try {
        const [health, info] = await Promise.all([checkHealth(), getModelInfo()]);
        if (mounted) {
          setBackendHealthy(Boolean(health?.model_loaded));
          setModelInfo(info);
        }
      } catch {
        if (mounted) {
          setBackendHealthy(false);
        }
      }
    }
    fetchBackendStatus();
    return () => {
      mounted = false;
    };
  }, []);

  return (
    <div className="app-shell">
      <Navbar
        activePage={activePage}
        onNavigate={setActivePage}
        backendHealthy={backendHealthy}
      />
      {activePage === "landing" ? (
        <LandingPage
          onStartPrediction={() => setActivePage("predictor")}
          modelInfo={modelInfo}
        />
      ) : (
        <PredictorPage />
      )}
    </div>
  );
}
