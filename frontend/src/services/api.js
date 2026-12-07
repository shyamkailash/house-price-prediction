import axios from "axios";

const API_BASE_URL = import.meta.env?.VITE_API_BASE_URL || "http://127.0.0.1:8000";

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 15000,
  headers: {
    "Content-Type": "application/json",
  },
});

export function extractApiErrorMessage(error) {
  if (!error.response) {
    return "Unable to reach the prediction backend. Ensure the FastAPI server is running on http://127.0.0.1:8000.";
  }

  const { status, data } = error.response;
  if (data && Array.isArray(data.detail)) {
    const messages = data.detail.map((item) => {
      const loc = Array.isArray(item.loc) ? item.loc.join(" -> ") : "input";
      return `${loc}: ${item.msg}`;
    });
    return `Validation Error (${status}): ${messages.join("; ")}`;
  }

  if (data && typeof data.detail === "string") {
    return `Error (${status}): ${data.detail}`;
  }

  return `Request failed with status ${status}.`;
}

export async function checkHealth() {
  const response = await apiClient.get("/api/health");
  return response.data;
}

export async function getModelInfo() {
  const response = await apiClient.get("/api/model-info");
  return response.data;
}

export async function predictHousePrice(payload) {
  const response = await apiClient.post("/api/predict", payload);
  return response.data;
}
