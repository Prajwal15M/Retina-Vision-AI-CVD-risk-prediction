"""Grad-CAM overlay generator for the CVD Keras image model."""

from __future__ import annotations

import base64
import io
from typing import Any, Optional

import numpy as np


_IMG_SIZE = (224, 224)


def overlay_gradcam(image_rgb_uint8: np.ndarray, heatmap_2d: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a 2D float heatmap [0..1] onto an RGB uint8 image array [H, W, 3].
    
    Ensures target size (w, h) is correctly passed to cv2.resize in (width, height) order,
    preventing any aspect-ratio transposing, oval distortion, or offset alignment errors.
    """
    import cv2
    h, w = image_rgb_uint8.shape[:2]                # numpy shape order: (height, width)
    heatmap_resized = cv2.resize(heatmap_2d, (w, h)) # cv2.resize size tuple order: (width, height) — explicitly (w, h)
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    
    blended = (1.0 - alpha) * image_rgb_uint8.astype(np.float32) + alpha * heatmap_color.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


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
        orig_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        orig_arr = np.array(orig_img)  # Preserves full resolution and aspect ratio (H, W, 3)

        img_input = orig_img.resize(_IMG_SIZE)
        x = np.array(img_input, dtype=np.float32)
        x_batch = np.expand_dims(x, 0)

        # ── Find submodel (e.g. EfficientNet) or treat outer model as base ──
        base_model = None
        for layer in image_model.layers:
            if "efficientnet" in layer.name.lower() or (
                isinstance(layer, tf.keras.Model) and len(layer.layers) > 10
            ):
                base_model = layer
                break

        if base_model is not None:
            # ── Two-stage Grad-CAM for nested architecture ───────────
            last_conv_name = None
            for layer in reversed(base_model.layers):
                if "conv" in layer.name.lower():
                    last_conv_name = layer.name
                    break

            if last_conv_name is None:
                print("[Grad-CAM] Could not find conv layer inside base model.")
                return None

            last_conv_layer = base_model.get_layer(last_conv_name)
            base_grad_model = tf.keras.Model(
                base_model.input, [last_conv_layer.output, base_model.output]
            )

            head_layers = []
            found_base = False
            for layer in image_model.layers:
                if layer is base_model or layer.name == base_model.name:
                    found_base = True
                    continue
                if found_base:
                    head_layers.append(layer)

            with tf.GradientTape() as tape:
                conv_out, base_out = base_grad_model(x_batch / 255.0, training=False)
                h = base_out
                for layer in head_layers:
                    h = layer(h, training=False)
                preds = h

                if preds.shape[-1] == 1:
                    score = preds[0, 0]
                else:
                    idx = min(target_class_idx, preds.shape[-1] - 1)
                    score = preds[0, idx]

            grads = tape.gradient(score, conv_out)
            if grads is None:
                print("[Grad-CAM] Gradient is None in two-stage approach.")
                return None

            pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
            cam = (conv_out[0] @ pooled[..., tf.newaxis]).numpy()
            cam = np.squeeze(cam)
        else:
            # ── Single-stage Grad-CAM for flat architecture ───────────
            last_conv = None
            for layer in reversed(image_model.layers):
                try:
                    out_shape = layer.output_shape
                    if isinstance(out_shape, list):
                        out_shape = out_shape[0]
                    if len(out_shape) == 4 and "input" not in layer.name.lower():
                        last_conv = layer.name
                        break
                except Exception:
                    continue

            if last_conv is None:
                print("[Grad-CAM] Could not find conv layer in model.")
                return None

            conv_layer = image_model.get_layer(last_conv)
            grad_model = tf.keras.Model(
                inputs=image_model.inputs,
                outputs=[conv_layer.output, image_model.output],
            )

            with tf.GradientTape() as tape:
                conv_out, preds = grad_model(x_batch / 255.0, training=False)
                tape.watch(conv_out)
                if preds.shape[-1] == 1:
                    score = preds[0, 0]
                else:
                    idx = min(target_class_idx, preds.shape[-1] - 1)
                    score = preds[0, idx]

            grads = tape.gradient(score, conv_out)
            if grads is None:
                print("[Grad-CAM] Gradient is None in single-stage approach.")
                return None

            pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
            cam = tf.reduce_sum(conv_out[0] * pooled, axis=-1).numpy()

        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam /= cam.max()

        # ── Overlay onto original aspect-ratio image ─────────────────
        blended = overlay_gradcam(orig_arr, cam, alpha=0.45)

        out = Image.fromarray(blended)
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    except Exception as exc:
        import traceback
        print("GRAD-CAM FAILURE:", str(exc))
        print(traceback.format_exc())
        return None
