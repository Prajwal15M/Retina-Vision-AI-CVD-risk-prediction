/**
 * FundusUpload.jsx
 *
 * Drop-zone upload component with two-layer validation:
 *   Layer 1 (instant, client-side): file type, file size, image dimensions
 *   Layer 2 (server-side):          fundus heuristic check via /validate-image
 *
 * Props:
 *   onImageAccepted(file, previewUrl) — called when image passes both layers
 *   onImageRejected(reason)           — called when image fails either layer
 */

import { useState, useRef, useCallback } from "react";

const API_BASE         = "http://localhost:8000";
const MAX_SIZE_MB      = 10;
const ALLOWED_TYPES    = ["image/jpeg", "image/png", "image/jpg"];
const MIN_DIMENSION    = 200;   // px — fundus images are at least this big

// ── Error messages ────────────────────────────────────────────────────
const ERRORS = {
  type:       "Invalid file type. Please upload a JPG or PNG image.",
  size:       `File is too large. Maximum size is ${MAX_SIZE_MB}MB.`,
  dimension:  `Image is too small (minimum ${MIN_DIMENSION}×${MIN_DIMENSION}px). ` +
              "Please upload a higher-resolution fundus photograph.",
  network:    "Could not reach the server to validate the image. " +
              "Please check your connection and try again.",
};

// Status: idle | loading | valid | invalid
export default function FundusUpload({ onImageAccepted }) {
  const [status,     setStatus]     = useState("idle");
  const [preview,    setPreview]    = useState(null);
  const [errorMsg,   setErrorMsg]   = useState(null);
  const [dragOver,   setDragOver]   = useState(false);
  const [fileName,   setFileName]   = useState(null);
  const inputRef                    = useRef(null);

  // ── Client-side checks ───────────────────────────────────────────
  function clientValidate(file) {
    if (!ALLOWED_TYPES.includes(file.type)) {
      return ERRORS.type;
    }
    if (file.size > MAX_SIZE_MB * 1024 * 1024) {
      return ERRORS.size;
    }
    return null;  // pass
  }

  // Check minimum image dimensions using a temporary Image object
  function checkDimensions(file) {
    return new Promise((resolve) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        if (img.naturalWidth < MIN_DIMENSION || img.naturalHeight < MIN_DIMENSION) {
          resolve(ERRORS.dimension);
        } else {
          resolve(null);  // pass
        }
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        resolve("Could not read the image file. Please try a different file.");
      };
      img.src = url;
    });
  }

  // ── Server-side fundus validation ────────────────────────────────
  async function serverValidate(file) {
    const formData = new FormData();
    formData.append("image", file);

    try {
      const res  = await fetch(`${API_BASE}/validate-image`, {
        method: "POST",
        body:   formData,
      });
      const data = await res.json();

      if (!res.ok || !data.valid) {
        // data.error is the human-readable rejection reason from the backend
        return data.error || "This does not appear to be a retinal fundus image.";
      }
      return null;  // pass
    } catch {
      return ERRORS.network;
    }
  }

  // ── Main handler ─────────────────────────────────────────────────
  const handleFile = useCallback(async (file) => {
    // Reset state
    setStatus("loading");
    setErrorMsg(null);
    setPreview(null);

    // Layer 1: instant client-side checks
    const clientError = clientValidate(file);
    if (clientError) {
      setStatus("invalid");
      setErrorMsg(clientError);
      return;
    }

    // Layer 1b: dimension check
    const dimError = await checkDimensions(file);
    if (dimError) {
      setStatus("invalid");
      setErrorMsg(dimError);
      return;
    }

    // Show preview optimistically while server validates
    const previewUrl = URL.createObjectURL(file);
    setPreview(previewUrl);
    setFileName(file.name);

    // Layer 2: server-side fundus heuristic
    const serverError = await serverValidate(file);
    if (serverError) {
      URL.revokeObjectURL(previewUrl);
      setPreview(null);
      setFileName(null);
      setStatus("invalid");
      setErrorMsg(serverError);
      return;
    }

    // All checks passed
    setStatus("valid");
    onImageAccepted(file, previewUrl);
  }, [onImageAccepted]);

  // ── Drag-and-drop handlers ───────────────────────────────────────
  const onDrop = useCallback((e) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFile(file);
  }, [handleFile]);

  const onDragOver  = (e) => { e.preventDefault(); setDragOver(true);  };
  const onDragLeave = ()  => { setDragOver(false); };

  const onFileInput = (e) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
    e.target.value = "";   // reset so re-selecting the same file triggers onChange
  };

  const onZoneClick = () => inputRef.current?.click();

  // ── Styles (inline — swap for Tailwind/CSS-in-JS to match your theme) ──
  const zoneStyle = {
    border:        `2px dashed ${
      status === "valid"   ? "#00e5ff" :
      status === "invalid" ? "#ff4d4d" :
      dragOver             ? "#a78bfa" : "#334155"
    }`,
    borderRadius:  "12px",
    padding:       "40px 24px",
    textAlign:     "center",
    cursor:        status === "loading" ? "wait" : "pointer",
    background:    dragOver ? "rgba(167,139,250,0.05)" : "transparent",
    transition:    "border-color 0.2s, background 0.2s",
    position:      "relative",
  };

  return (
    <div style={{ width: "100%" }}>
      {/* Hidden file input */}
      <input
        ref={inputRef}
        type="file"
        accept=".jpg,.jpeg,.png"
        style={{ display: "none" }}
        onChange={onFileInput}
      />

      {/* Drop zone */}
      <div
        style={zoneStyle}
        onClick={onZoneClick}
        onDrop={onDrop}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
      >
        {/* Loading spinner */}
        {status === "loading" && (
          <div>
            <div className="spinner" />
            <p style={{ color: "#94a3b8", marginTop: 12 }}>
              Validating image...
            </p>
          </div>
        )}

        {/* Valid state — show thumbnail */}
        {status === "valid" && preview && (
          <div>
            <img
              src={preview}
              alt="Fundus preview"
              style={{
                width:        120,
                height:       120,
                objectFit:    "cover",
                borderRadius: "50%",
                border:       "3px solid #00e5ff",
                marginBottom: 12,
              }}
            />
            <p style={{ color: "#00e5ff", fontWeight: 600 }}>
              ✅ Retinal image accepted
            </p>
            <p style={{ color: "#64748b", fontSize: 13, marginTop: 4 }}>
              {fileName}
            </p>
            <p style={{ color: "#64748b", fontSize: 12, marginTop: 8 }}>
              Click to upload a different image
            </p>
          </div>
        )}

        {/* Idle or invalid state — show drop zone */}
        {(status === "idle" || status === "invalid") && (
          <div>
            <div style={{ fontSize: 40, marginBottom: 12 }}>
              {status === "invalid" ? "❌" : "⬆️"}
            </div>
            <p style={{ color: "#e2e8f0", fontWeight: 600, fontSize: 16 }}>
              Drop Retinal Fundus Image Here
            </p>
            <p style={{ color: "#64748b", fontSize: 13, marginTop: 6 }}>
              or click to browse files
            </p>
            <p style={{ color: "#475569", fontSize: 12, marginTop: 8 }}>
              Supports: JPG, PNG · Max 10MB · Must be a fundus camera photograph
            </p>
          </div>
        )}
      </div>

      {/* Error message — shown below the zone */}
      {status === "invalid" && errorMsg && (
        <div
          style={{
            marginTop:    12,
            padding:      "12px 16px",
            background:   "rgba(255,77,77,0.08)",
            border:       "1px solid rgba(255,77,77,0.3)",
            borderRadius: 8,
            display:      "flex",
            gap:          10,
            alignItems:   "flex-start",
          }}
        >
          <span style={{ fontSize: 18, flexShrink: 0 }}>⚠️</span>
          <div>
            <p style={{ color: "#ff4d4d", fontWeight: 600, fontSize: 14, margin: 0 }}>
              Invalid Image
            </p>
            <p style={{ color: "#fca5a5", fontSize: 13, margin: "4px 0 0" }}>
              {errorMsg}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
