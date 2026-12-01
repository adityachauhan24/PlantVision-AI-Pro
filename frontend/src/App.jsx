
import { useEffect, useState } from "react";
import "./App.css";

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!file) return;

    const url = URL.createObjectURL(file);
    setPreview(url);

    return () => URL.revokeObjectURL(url);
  }, [file]);

  function handleFile(event) {
    const selected = event.target.files?.[0];
    if (!selected) return;

    setFile(selected);
    setResult(null);
    setError("");
  }

  async function analyze() {
    if (!file || loading) return;

    setLoading(true);
    setResult(null);
    setError("");

    const formData = new FormData();
    formData.append("file", file);

    try {
      const API_URL =
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const response = await fetch(`${API_URL}/predict`, {
  method: "POST",
  body: formData,
});

      if (!response.ok) {
        const details = await response.json().catch(() => ({}));
        throw new Error(
          details.detail || "Unable to analyze image"
        );
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  // Supports both:
  // "Tomato___Late_blight" and
  // "Tomato   Late Blight"
  function formatPrediction(value) {
    const raw = String(value || "").trim();

    if (raw.toLowerCase().includes("background_without_leaves") ||
        raw.toLowerCase() === "background without leaves") {
      return {
        crop: "No Leaf Detected",
        condition: "Background image",
        healthy: false,
        background: true,
      };
    }

    const parts = raw.includes("___")
      ? raw.split("___")
      : raw.split(/\s{2,}/);

    if (parts.length >= 2) {
      const crop = parts[0]
        .replace(/[_ ,]+/g, " ")
        .trim();

      const condition = parts.slice(1)
        .join(" ")
        .replace(/_/g, " ")
        .trim();

      return {
        crop,
        condition,
        healthy: condition.toLowerCase() === "healthy",
        background: false,
      };
    }

    return {
      crop: "Prediction",
      condition: raw.replace(/\s+/g, " "),
      healthy: raw.toLowerCase().endsWith("healthy"),
      background: false,
    };
  }

  const prediction = result
    ? formatPrediction(result.class_name || result.disease)
    : null;

  return (
    <div className="container">
      <header className="app-header">
        <div className="brand-icon">🌿</div>
        <h1>
          PlantVision <span>AI</span>
        </h1>
        <p>
          Intelligent Plant Disease Detection & Segmentation
        </p>
        <div className="model-info">
          14 Plant Types · 39 Categories · AI-Powered Analysis
        </div>
      </header>

      <div className="controls">
        <input
          type="file"
          accept="image/jpeg,image/png,image/webp"
          onChange={handleFile}
        />

        <button
          onClick={analyze}
          disabled={!file || loading}
        >
          {loading ? "Analyzing..." : "Analyze Leaf"}
        </button>
      </div>

      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      <div className="images">
        <div className="image-card">
          <h3>Original Image</h3>

          {preview ? (
            <img src={preview} alt="Uploaded leaf" />
          ) : (
            <div className="placeholder">
              Upload an image to get started
            </div>
          )}
        </div>

        <div className="image-card">
          <h3>Detected Regions</h3>

          {result?.overlay_image ? (
            <img
              src={`data:image/png;base64,${result.overlay_image}`}
              alt="Predicted affected regions highlighted in red"
            />
          ) : (
            <div className="placeholder">
              {loading
                ? "Analyzing leaf..."
                : "Your result will appear here"}
            </div>
          )}
        </div>
      </div>

      {result && prediction && (
        <section className="result">
          <p className="result-label">ANALYSIS RESULT</p>

          <div className="result-content">
            <div>
              <p className="result-crop">{prediction.crop}</p>
              <h2>{prediction.condition}</h2>
              <p className="result-description">
                {prediction.background
                  ? "The classifier detected a background image."
                  : prediction.healthy
                  ? "The classifier predicts a healthy leaf."
                  : "Predicted plant disease"}
              </p>
            </div>

            <div className="confidence-box">
              <span>Model Confidence</span>
              <strong>{Number(result.confidence).toFixed(2)}%</strong>
            </div>
          </div>

          {result.confidence < 60 && (
            <p className="confidence-warning">
              Low confidence prediction. Try a clearer leaf
              image. The predicted category may be incorrect.
            </p>
          )}
        </section>
      )}

      <p className="note">
        Supports 39 PlantVillage categories across 14 plant types.
        Disease-region highlighting is experimental. Predictions
        are not guaranteed, especially for unsupported plants
        or real-world conditions.
      </p>
    </div>
  );
}

export default App;
