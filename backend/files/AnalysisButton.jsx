/**
 * AnalysisButton.jsx
 *
 * Shows how to wire your existing "Run AI Analysis" button
 * to both models via the FastAPI backend.
 *
 * Drop this pattern into whichever component owns Step 2 (Patient Info).
 */

import { useState } from "react";
import { runAnalysis } from "./cvdApi";

export default function AnalysisButton({ imageFile, formValues, onResult }) {
  const [loading, setLoading]   = useState(false);
  const [error,   setError]     = useState(null);

  // Map your frontend form fields → API shape
  // Adjust key names to match whatever your form state uses
  function buildPatientInfo(form) {
    // Your form collects BMI, not height+weight separately.
    // We estimate weight from BMI + a default height if height isn't collected.
    // Better: add a Height field to your form, or derive from BMI
    const height = form.height ?? 170;                     // cm — add to your form
    const weight = form.bmi
      ? form.bmi * Math.pow(height / 100, 2)              // derive weight from BMI
      : form.weight;

    return {
      age:          Number(form.age),
      gender:       form.gender === "Male" ? 2 : 1,        // match cardio_train convention
      height:       height,
      weight:       weight,
      systolic_bp:  Number(form.systolicBp),
      diastolic_bp: Number(form.diastolicBp),
      cholesterol:  Number(form.cholesterol),              // mg/dL
      glucose:      Number(form.bloodGlucose),             // mg/dL
      smoking:      form.smokingStatus?.toLowerCase() ?? "never",
      alcohol:      0,                                     // not in your form — default 0
      active:       1,                                     // not in your form — default 1
    };
  }

  async function handleRunAnalysis() {
    if (!imageFile) {
      setError("Please upload a retinal fundus image first.");
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const patientInfo = buildPatientInfo(formValues);
      const result      = await runAnalysis(imageFile, patientInfo);
      onResult(result);   // pass result up to parent → navigate to Step 3
    } catch (err) {
      setError(err.message || "Analysis failed. Please try again.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      {error && (
        <p style={{ color: "#ff4d4d", marginBottom: 8, fontSize: 14 }}>
          ⚠️ {error}
        </p>
      )}

      <button
        onClick={handleRunAnalysis}
        disabled={loading}
        style={{ opacity: loading ? 0.7 : 1, cursor: loading ? "wait" : "pointer" }}
      >
        {loading ? "⏳ Analyzing..." : "⚡ Run AI Analysis"}
      </button>
    </div>
  );
}


/**
 * Step 3 — Analysis Results component
 * Receives the result object from runAnalysis() and displays it.
 */
export function AnalysisResults({ result }) {
  if (!result) return null;

  const { image_model, tabular_model, combined } = result;

  return (
    <div className="results">

      {/* Combined headline */}
      <h2>Combined Risk: {combined.risk_level}</h2>
      <p>{combined.explanation}</p>

      {/* Image model card */}
      <div className="card">
        <h3>Retinal Image Analysis</h3>
        <p>Prediction: <strong>{image_model.prediction}</strong></p>
        <p>Confidence: {(image_model.confidence * 100).toFixed(1)}%
          <span> — {image_model.confidence_label}</span>
        </p>
        <div className="prob-bars">
          {Object.entries(image_model.probabilities).map(([cls, prob]) => (
            <div key={cls}>
              <span>{cls}</span>
              <div style={{ width: `${prob * 100}%`, background: "#00e5ff", height: 8 }} />
              <span>{(prob * 100).toFixed(1)}%</span>
            </div>
          ))}
        </div>
      </div>

      {/* Tabular model card */}
      <div className="card">
        <h3>Clinical Data Analysis</h3>
        <p>Prediction: <strong>{tabular_model.prediction}</strong></p>
        <p>CVD Probability: {(tabular_model.probability * 100).toFixed(1)}%</p>
        <div className="breakdown">
          {Object.entries(tabular_model.model_breakdown).map(([model, prob]) => (
            <div key={model}>
              <span>{model}</span>
              <span>{(prob * 100).toFixed(1)}%</span>
            </div>
          ))}
        </div>
      </div>

      <p className="disclaimer">
        ⚠️ This is a research prototype using heuristic risk labels.
        Not a clinical diagnostic tool. Consult a qualified physician.
      </p>
    </div>
  );
}
