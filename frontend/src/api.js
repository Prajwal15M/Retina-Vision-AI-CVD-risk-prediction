const API_URL = 'http://127.0.0.1:8001';

export async function predictCVD(imageFile, patientData) {
  const formData = new FormData();
  formData.append('image', imageFile);
  formData.append('age',          patientData.age);
  formData.append('gender',       patientData.gender);
  formData.append('height',       patientData.height);
  formData.append('weight',       patientData.weight);
  formData.append('systolic_bp',  patientData.systolic_bp);
  formData.append('diastolic_bp', patientData.diastolic_bp);
  formData.append('cholesterol',  patientData.cholesterol);
  formData.append('glucose',      patientData.glucose);
  formData.append('smoking',      patientData.smoking);
  formData.append('alcohol',      patientData.alcohol);
  formData.append('active',       patientData.active);

  const response = await fetch(`${API_URL}/predict`, { method: 'POST', body: formData });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || `API Error: ${response.status}`);
  }
  return response.json();
}

export async function checkHealth() {
  try {
    const response = await fetch(`${API_URL}/health`);
    return await response.json();
  } catch {
    return { status: 'error' };
  }
}
