"""Grad-CAM explainability module for RetinaReach.

Generates approximate spatial attention heatmaps for supported CNN architectures.
Does NOT claim highlighted regions prove disease or represent clinically validated explanations.
"""
import cv2
import numpy as np
import tensorflow as tf
from src.config import IMAGE_SIZE
from src.preprocessing import load_image_rgb, preprocess_for_model


def _find_last_conv_layer(model: tf.keras.Model):
    """Find the last 4D convolutional layer or nested backbone conv layer."""
    # Check top-level layers in reverse
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.Model):
            # Nested backbone like EfficientNetB0
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D):
                    return layer, sub.name
        if isinstance(layer, tf.keras.layers.Conv2D):
            return None, layer.name
    return None, None


def _generate_tflite_occlusion_cam(
    tflite_model,
    tensor: np.ndarray,
    base_vis: np.ndarray,
    class_index: int | None = None,
    grid_size: int = 7,
    alpha: float = 0.42,
) -> dict:
    """Compute a 7x7 spatial occlusion-sensitivity attribution map for TFLite models.

    Matches EfficientNetB0's 7x7 final convolutional spatial grid without requiring
    tf.GradientTape backpropagation through TFLite flatbuffers.
    """
    try:
        base_probs = tflite_model.predict_tensor(tensor)
        if class_index is None:
            class_index = int(np.argmax(base_probs))
        base_score = float(base_probs[class_index])

        h, w = IMAGE_SIZE
        patch_h = h // grid_size
        patch_w = w // grid_size
        fill_val = float(np.mean(tensor))
        importance = np.zeros((grid_size, grid_size), dtype=np.float32)

        for gy in range(grid_size):
            for gx in range(grid_size):
                occluded = tensor.copy()
                y0, y1 = gy * patch_h, (gy + 1) * patch_h if gy < grid_size - 1 else h
                x0, x1 = gx * patch_w, (gx + 1) * patch_w if gx < grid_size - 1 else w
                occluded[:, y0:y1, x0:x1, :] = fill_val
                occ_probs = tflite_model.predict_tensor(occluded)
                drop = max(0.0, base_score - float(occ_probs[class_index]))
                importance[gy, gx] = drop

        max_imp = float(np.max(importance))
        if max_imp > 0:
            importance = importance / max_imp
        else:
            importance = np.zeros_like(importance)
    except Exception as exc:
        return {
            "supported": False,
            "reason": f"TFLite spatial attribution unavailable: {exc}",
            "original": base_vis,
            "heatmap": None,
            "overlay": None,
        }

    heatmap_resized = cv2.resize(importance, IMAGE_SIZE, interpolation=cv2.INTER_CUBIC)
    heatmap_resized = np.clip(heatmap_resized, 0.0, 1.0)
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(np.clip(base_vis * (1.0 - alpha) + heatmap_rgb * alpha, 0, 255))

    return {
        "supported": True,
        "target_layer": f"tflite_occlusion_{grid_size}x{grid_size}",
        "original": base_vis,
        "heatmap": heatmap_rgb,
        "overlay": overlay,
        "explanation": (
            "Spatial Attribution (7x7 Occlusion Sensitivity on FP16 TFLite) highlights retinal regions "
            "whose masking most strongly reduces the predicted class probability. This is an approximate "
            "model visualization for research explainability, NOT clinical proof of disease."
        ),
    }


def generate_gradcam(
    model,
    source,
    class_index: int | None = None,
    mode: str = "efficientnet",
    alpha: float = 0.42,
) -> dict:
    """Compute Grad-CAM (Keras) or 7x7 Occlusion Spatial Attribution (TFLite) on a retinal image."""
    rgb = load_image_rgb(source)
    tensor = preprocess_for_model(rgb, mode=mode)
    base_vis = cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)

    if model is None:
        return {
            "supported": False,
            "reason": "Model is not loaded.",
            "original": base_vis,
            "heatmap": None,
            "overlay": None,
        }

    # Support TFLiteRetinaReachModel directly
    if hasattr(model, "predict_tensor"):
        return _generate_tflite_occlusion_cam(
            model, tensor, base_vis, class_index=class_index, alpha=alpha
        )

    nested_model, conv_name = _find_last_conv_layer(model)
    if conv_name is None:
        return {
            "supported": False,
            "reason": "No convolutional layer found for Grad-CAM.",
            "original": base_vis,
            "heatmap": None,
            "overlay": None,
        }

    try:
        if nested_model is not None:
            # Build a functional graph through the nested backbone to the classifier head
            backbone_conv = nested_model.get_layer(conv_name).output
            backbone_out = nested_model.output
            grad_backbone = tf.keras.Model(
                inputs=nested_model.inputs,
                outputs=[backbone_conv, backbone_out],
            )
            head_layers = []
            passed_backbone = False
            for lyr in model.layers:
                if lyr is nested_model:
                    passed_backbone = True
                    continue
                if passed_backbone:
                    head_layers.append(lyr)

            with tf.GradientTape() as tape:
                inputs_tf = tf.cast(tensor, tf.float32)
                conv_outputs, x = grad_backbone(inputs_tf, training=False)
                tape.watch(conv_outputs)
                for lyr in head_layers:
                    x = lyr(x, training=False)
                preds = x
                if class_index is None:
                    class_index = int(tf.argmax(preds[0]))
                loss = preds[:, class_index]
        else:
            grad_model = tf.keras.Model(
                inputs=model.inputs,
                outputs=[model.get_layer(conv_name).output, model.output],
            )
            with tf.GradientTape() as tape:
                inputs_tf = tf.cast(tensor, tf.float32)
                conv_outputs, preds = grad_model(inputs_tf, training=False)
                if class_index is None:
                    class_index = int(tf.argmax(preds[0]))
                loss = preds[:, class_index]

        grads = tape.gradient(loss, conv_outputs)
        if grads is None:
            raise ValueError("Gradients are None for target conv layer.")

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs_0 = conv_outputs[0]
        heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs_0), axis=-1)
        heatmap = tf.maximum(heatmap, 0)
        max_val = tf.reduce_max(heatmap)
        if max_val > 0:
            heatmap = heatmap / max_val
        heatmap_np = heatmap.numpy()
    except Exception as exc:
        return {
            "supported": False,
            "reason": f"Grad-CAM computation unavailable: {exc}",
            "original": base_vis,
            "heatmap": None,
            "overlay": None,
        }

    heatmap_resized = cv2.resize(heatmap_np, IMAGE_SIZE)
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(np.clip(base_vis * (1.0 - alpha) + heatmap_rgb * alpha, 0, 255))

    return {
        "supported": True,
        "target_layer": conv_name,
        "original": base_vis,
        "heatmap": heatmap_rgb,
        "overlay": overlay,
        "explanation": (
            "Grad-CAM highlights regions that contributed most strongly to the model's "
            f"prediction (layer '{conv_name}'). This is an approximate model visualization "
            "for research explainability, NOT clinical proof of disease."
        ),
    }
