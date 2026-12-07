import { useState } from "react";
import PropertyForm from "../components/PropertyForm";
import PredictionResult from "../components/PredictionResult";
import { extractApiErrorMessage, predictHousePrice } from "../services/api";

export default function PredictorPage() {
  const [predictionResult, setPredictionResult] = useState(null);
  const [submittedPayload, setSubmittedPayload] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState(null);

  async function handlePredict(payload) {
    setIsLoading(true);
    setErrorMessage(null);
    setSubmittedPayload(payload);

    try {
      const data = await predictHousePrice(payload);
      setPredictionResult(data);
    } catch (err) {
      setPredictionResult(null);
      setErrorMessage(extractApiErrorMessage(err));
    } finally {
      setIsLoading(false);
    }
  }

  return (
    <main className="container predictor-page">
      <div className="page-intro">
        <h1>Property Price Estimator</h1>
        <p className="muted-text">
          Fill in the property details below to request a live valuation from the FastAPI ML backend.
        </p>
      </div>

      <div className="predictor-layout">
        <PropertyForm onSubmit={handlePredict} isLoading={isLoading} />
        <PredictionResult
          result={predictionResult}
          submittedPayload={submittedPayload}
          isLoading={isLoading}
          error={errorMessage}
        />
      </div>
    </main>
  );
}
