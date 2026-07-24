"""Grad-CAM overlay generator for the CVD Keras image model."""

from __future__ import annotations

import base64
import io
from typing import Any, Optional

import numpy as np


_IMG_SIZE = (224, 224)


def make_gradcam_overlay_base64(
    *,
    image_bytes: bytes,
    image_model: Any,
    target_class_idx: int = 2,
) -> Optional[str]:
    """Return a base64-encoded PNG of the Grad-CAM heatmap blended onto the
    original image, or None if anything fails."""
    if image_model is None:
        return None
    try:
        import tensorflow as tf
        from PIL import Image

        # ── Preprocess ────────────────────────────────────────────────
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize(_IMG_SIZE)
        x = np.array(img, dtype=np.float32) / 255.0
        x = np.expand_dims(x, 0)  # (1, H, W, 3)

        # ── Find last Conv layer ───────────────────────────────────────
        last_conv = None
        for layer in reversed(image_model.layers):
            if hasattr(layer, 'output') and hasattr(layer.output, 'shape') and len(layer.output.shape) == 4:
                if "input" not in layer.name.lower():
                    last_conv = layer.name
                    break
        if last_conv is None:
            return None

        # ── Grad-CAM ──────────────────────────────────────────────────
        layer_names = [l.name for l in image_model.layers]
        layer_idx = layer_names.index(last_conv)
        
        with tf.GradientTape() as tape:
            conv_out = x
            for layer in image_model.layers[:layer_idx+1]:
                if "input" in layer.name.lower(): continue
                try:
                    conv_out = layer(conv_out, training=False)
                except TypeError:
                    conv_out = layer(conv_out)
            
            tape.watch(conv_out)
            
            preds = conv_out
            for layer in image_model.layers[layer_idx+1:]:
                try:
                    preds = layer(preds, training=False)
                except TypeError:
                    preds = layer(preds)
                    
            # preds shape: (1, num_classes) or (1, 1)
            if preds.shape[-1] == 1:
                score = preds[0, 0]
            else:
                idx = min(target_class_idx, preds.shape[-1] - 1)
                score = preds[0, idx]

        grads = tape.gradient(score, conv_out)          # (1, h, w, c)
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))  # (c,)
        cam = tf.reduce_sum(conv_out[0] * pooled, axis=-1).numpy()  # (h, w)
        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam /= cam.max()

        # ── Resize & colorise ─────────────────────────────────────────
        import cv2
        cam_resized = cv2.resize(cam, _IMG_SIZE)
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        orig = np.array(img)
        blended = (0.55 * orig + 0.45 * heatmap).clip(0, 255).astype(np.uint8)

        out = Image.fromarray(blended)
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    except Exception as exc:
        print(f"[WARN] Grad-CAM failed: {exc}")
        return None
