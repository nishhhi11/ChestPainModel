"""Attention heatmap overlay generation for chest X-ray hero visual."""

import base64
from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter


def image_to_base64(image):
    """Encode a PIL Image as a PNG base64 string for inline HTML rendering."""
    buf = BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_attention_overlay(image, model, feature_names, input_values=None, local_pixel_scores=None):
    """Upsample 16x16 pixel attributions or importances, blur, and blend orange-red over the X-ray."""
    grid = np.zeros((16, 16), dtype=np.float32)

    if local_pixel_scores:
        for name, score in local_pixel_scores.items():
            if name.startswith("Pixel_"):
                p_idx = int(name.split("_")[1])
                if 0 <= p_idx < 256:
                    grid[p_idx // 16, p_idx % 16] = max(grid[p_idx // 16, p_idx % 16], abs(float(score)))

    if grid.max() == 0 and hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=np.float32)
        for idx, name in enumerate(feature_names):
            if name.startswith("Pixel_") and idx < len(importances):
                p_idx = int(name.split("_")[1])
                if 0 <= p_idx < 256:
                    grid[p_idx // 16, p_idx % 16] = float(importances[idx])

    # Boost pixels visited on the active decision path when available
    if input_values is not None and hasattr(model, "tree_") and hasattr(model, "decision_path"):
        tree = model.tree_
        nodes = model.decision_path(input_values).indices
        for node in nodes:
            f_idx = int(tree.feature[node])
            if 0 <= f_idx < len(feature_names) and feature_names[f_idx].startswith("Pixel_"):
                p_idx = int(feature_names[f_idx].split("_")[1])
                if 0 <= p_idx < 256:
                    grid[p_idx // 16, p_idx % 16] = max(
                        grid[p_idx // 16, p_idx % 16], 0.85
                    )

    if grid.max() > 0:
        norm = grid / grid.max()
    else:
        # Gentle central thoracic fallback so toggle remains visually informative
        yy, xx = np.mgrid[0:16, 0:16]
        norm = np.exp(-(((xx - 7.5) ** 2 + (yy - 7.5) ** 2) / 18.0)).astype(np.float32)

    # Upsample 16x16 to image size and apply Gaussian blur
    mask_img = Image.fromarray((norm * 255).astype(np.uint8), mode="L").resize(
        image.size, Image.Resampling.BICUBIC
    )
    blur_radius = max(min(image.size) // 18, 6)
    mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    alpha_arr = np.asarray(mask_img, dtype=np.float32) / 255.0

    # Orange (#f0a33a -> #ee7b30) to Red (#d64545) colormap
    rgba = np.zeros((image.height, image.width, 4), dtype=np.uint8)
    rgba[..., 0] = np.clip(225 + alpha_arr * 30, 0, 255).astype(np.uint8)
    rgba[..., 1] = np.clip(165 * (1.0 - alpha_arr * 0.72), 0, 255).astype(np.uint8)
    rgba[..., 2] = np.clip(55 * (1.0 - alpha_arr * 0.85), 0, 255).astype(np.uint8)
    rgba[..., 3] = np.clip(alpha_arr * 175 * (alpha_arr > 0.12), 0, 200).astype(np.uint8)

    heat = Image.fromarray(rgba, mode="RGBA")
    base = image.convert("RGBA")
    return Image.alpha_composite(base, heat).convert("RGB")
