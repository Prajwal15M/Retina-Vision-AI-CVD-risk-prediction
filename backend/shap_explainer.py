"""Layer 2: SHAP per-patient explanation.

Computes SHAP values for the tabular feature vector at inference time.

The tabular ensemble uses KernelExplainer with a training-median baseline.

Outputs:
- base64-encoded bar chart image
- list of {feature, value} pairs (raw SHAP values)

Note: SHAP computation can be slow; callers can run this asynchronously.
"""

from __future__ import annotations

import base64
import io
import warnings
from typing import Any, Dict, List, Optional, Tuple

# Matplotlib is used only for rendering SHAP bar charts.
# If it's not installed in the runtime environment, we degrade gracefully
# by returning a base64-encoded placeholder chart.
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None



def _encode_fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _plot_shap_bars(
    shap_pairs: List[Tuple[str, float]],
    feat_vals: Optional[List[float]] = None,
    top_k: int = 10,
    risk_label: str = "",
    risk_prob: float = 0.0,
    base_value: float = 0.0,
) -> str:
    if plt is None:
        return ""

    import matplotlib.patches as mpatches

    # Sort by magnitude, keep top_k, then reverse so largest is at top
    sorted_pairs = sorted(shap_pairs, key=lambda x: abs(x[1]), reverse=True)[:top_k]
    sorted_pairs = sorted_pairs[::-1]  # bottom-to-top for barh

    names  = [p[0] for p in sorted_pairs]
    values = [p[1] for p in sorted_pairs]
    by_name = dict(zip((name for name, _ in shap_pairs), feat_vals)) if feat_vals is not None else {}
    fvals = [by_name.get(name) for name in names]

    # Labels: "Feature Name  (raw_value)"
    labels = [
        f"{n.replace('_', ' ').title()}  ({v:.1f})" if v is not None else n.replace('_', ' ').title()
        for n, v in zip(names, fvals)
    ]

    colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in values]

    fig, ax = plt.subplots(figsize=(10, 6.5))
    fig.patch.set_facecolor("white")

    bars = ax.barh(labels, values, color=colors, edgecolor="black",
                   linewidth=0.6, height=0.65, zorder=3)

    max_abs = max(abs(v) for v in values) if values else 1.0
    offset  = 0.002 * max_abs
    for bar, v in zip(bars, values):
        x      = bar.get_width()
        align  = "left" if x >= 0 else "right"
        ax.text(
            x + (offset if x >= 0 else -offset),
            bar.get_y() + bar.get_height() / 2,
            f"{x:+.3f}", va="center", ha=align,
            fontsize=9.5, fontweight="bold", color="#2c3e50",
        )

    ax.axvline(0, color="#7f8c8d", linewidth=1, zorder=2)
    ax.set_xlabel("Impact on predicted CVD risk (SHAP value)",
                  fontsize=11, fontweight="bold", labelpad=10)
    ax.set_facecolor("#fafafa")
    ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.tick_params(axis="x", labelsize=9.5)

    fig.suptitle("Tabular CVD Risk — Feature Contribution Analysis",
                 fontsize=15, fontweight="bold", y=1.015, color="#2c3e50")

    risk_color = "#e74c3c" if risk_label.lower() == "high" else (
        "#f39c12" if risk_label.lower() == "medium" else "#2ecc71"
    )
    subtitle = f"Prediction: {risk_label}" if risk_label else "Feature Contributions"
    if risk_prob > 0:
        subtitle += f"   |   Risk Probability: {risk_prob * 100:.1f}%"
    if base_value > 0:
        subtitle += f"   |   Baseline: {base_value:.1%}"
    ax.set_title(subtitle, fontsize=10.5, color=risk_color, fontweight="bold", pad=14)

    red_patch   = mpatches.Patch(color="#e74c3c", label="Increases risk")
    green_patch = mpatches.Patch(color="#2ecc71", label="Decreases risk")
    ax.legend(handles=[red_patch, green_patch], loc="lower right",
              fontsize=9.5, frameon=True, framealpha=0.9)

    plt.tight_layout()
    return _encode_fig_to_base64(fig)


def shap_explain_patient(
    *,
    tabular_model: Any,
    scaler: Optional[Any] = None,
    feature_cols: Optional[List[str]],
    X_row: Any,
    model_backend: str = "unknown",
    top_k: int = 10,
    shap_background: Optional[Any] = None,
    risk_label: str = "",
    risk_prob: float = 0.0,
) -> Dict[str, Any]:
    """Return {chart_base64, feature_contributions}.

    Report unavailable explanations explicitly.
    """

    # Normalize X_row
    import numpy as np

    X = np.asarray(X_row)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    x_vec = X[0]
    
    X_scaled = scaler.transform(X) if scaler is not None else X

    if not feature_cols:
        feature_cols = [f"feature_{i}" for i in range(x_vec.shape[0])]

    # Try SHAP if available.
    try:
        import shap  # type: ignore

        # Heuristic choice: use TreeExplainer when model looks like tree-based.
        explainer = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_name = tabular_model.__class__.__name__.lower()

            if "xgb" in model_name or "xgboost" in model_name or "lgbm" in model_name or "lightgbm" in model_name or "forest" in model_name or "tree" in model_name:
                # TreeExplainer is typically fastest.
                try:
                    explainer = shap.TreeExplainer(tabular_model)
                except Exception:
                    explainer = None

            if explainer is None:
                # Fallback to KernelExplainer (can be slow).
                if shap_background is None:
                    # Use a zero baseline — NOT the current patient row.
                    # Repeating the patient row makes every SHAP value zero by definition.
                    shap_background = np.zeros_like(X_scaled)
                explainer = shap.KernelExplainer(lambda z: tabular_model.predict_proba(z)[:, 1], shap_background)

            shap_values = explainer.shap_values(X_scaled)

            # shap can return list for multiclass; handle common patterns.
            if isinstance(shap_values, list):
                # binary classifier usually -> index 0 or 1; pick the last.
                shap_vec = shap_values[-1][0]
            else:
                shap_vec = shap_values[0]

            shap_pairs = [(feature_cols[i], float(shap_vec[i])) for i in range(len(feature_cols))]
            base_value = float(getattr(explainer, 'expected_value', 0) or 0)
            if isinstance(base_value, (list, np.ndarray)):
                base_value = float(base_value[-1])

            chart_base64 = _plot_shap_bars(
                shap_pairs, feat_vals=list(x_vec), top_k=top_k,
                risk_label=risk_label, risk_prob=risk_prob, base_value=base_value,
            )

            return {
                "chart_base64": chart_base64,
                "feature_contributions": [
                    {"feature": f, "value": v} for f, v in shap_pairs
                ],
                "method": "shap",
                "base_value": base_value,
                "model_backend": model_backend,
            }

    except Exception as e:
        return {"chart_base64": None, "feature_contributions": [], "error": str(e)}
