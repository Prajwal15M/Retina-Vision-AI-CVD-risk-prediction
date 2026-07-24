/**
 * cvdApi.js
 * Drop this in your React src/ folder.
 * Call runAnalysis() when the user clicks "Run AI Analysis".
 */

const API_BASE = "http://localhost:8000";   // change to your deployed URL in production

/**
 * @param {File}   imageFile      - the fundus image file from your upload step
 * @param {Object} patientInfo    - values from your Patient Info form
 * @returns {Promise<Object>}     - prediction result from the backend
 *
 * patientInfo shape:
 * {
 *   age:          number,   // years  e.g. 45
 *   gender:       number,   // 1 = female, 2 = male
 *   height:       number,   // cm
 *   weight:       number,   // kg  (computed from BMI if not collected: weight = bmi * (height/100)^2)
 *   systolic_bp:  number,   // mmHg
 *   diastolic_bp: number,   // mmHg
 *   cholesterol:  number,   // mg/dL  e.g. 200
 *   glucose:      number,   // mg/dL  e.g. 100
 *   smoking:      string,   // "never" | "former" | "current"
 *   alcohol:      number,   // 0 or 1
 *   active:       number,   // 0 or 1
 * }
 */
export async function runAnalysis(imageFile, patientInfo) {
  const formData = new FormData();

  // Image
  formData.append("image", imageFile);

  // Patient fields — must match FastAPI Form(...) parameter names exactly
  formData.append("age",          patientInfo.age);
  formData.append("gender",       patientInfo.gender);
  formData.append("height",       patientInfo.height);
  formData.append("weight",       patientInfo.weight);
  formData.append("systolic_bp",  patientInfo.systolic_bp);
  formData.append("diastolic_bp", patientInfo.diastolic_bp);
  formData.append("cholesterol",  patientInfo.cholesterol);
  formData.append("glucose",      patientInfo.glucose);
  formData.append("smoking",      patientInfo.smoking);
  formData.append("alcohol",      patientInfo.alcohol  ?? 0);
  formData.append("active",       patientInfo.active   ?? 1);

  const response = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    body: formData,
    // Do NOT set Content-Type header — browser sets it automatically
    // with the correct multipart boundary when using FormData
  });

  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || `API error ${response.status}`);
  }

  return response.json();
  /**
   * Returns:
   * {
   *   image_model: {
   *     prediction: "Low" | "Medium" | "High",
   *     confidence: 0.739,
   *     confidence_label: "High confidence",
   *     probabilities: { Low: 0.74, Medium: 0.18, High: 0.08 }
   *   },
   *   tabular_model: {
   *     prediction: "HIGH CVD RISK" | "LOW CVD RISK",
   *     probability: 0.62,
   *     threshold_used: 0.5,
   *     model_breakdown: { XGBoost: 0.61, LightGBM: 0.63, RandomForest: 0.59, MLP: 0.64 }
   *   },
   *   combined: {
   *     risk_level: "Low" | "Medium" | "High",
   *     explanation: "Retinal image indicates High risk (87%). Clinical data indicates high cvd risk (74%)."
   *   }
   * }
   */
}


/**
 * Quick health check — call this on app load to confirm backend is reachable.
 * Show an error banner if it returns false.
 */
export async function checkBackendHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`, { method: "GET" });
    const data = await res.json();
    return data.models_loaded === true;
  } catch {
    return false;
  }
}
