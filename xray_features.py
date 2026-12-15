import numpy as np
import torch
from PIL import Image

WEIGHTS = "densenet121-res224-chex"
META_NAMES = ["Patient Age", "Gender", "View Position"]
PATHOLOGIES = ["Atelectasis", "Consolidation", "Pneumothorax", "Edema", "Effusion", "Pneumonia", "Cardiomegaly", "Lung Lesion", "Fracture", "Lung Opacity", "Enlarged Cardiomediastinum"]
SCORE_NAMES = [f"{name} score" for name in PATHOLOGIES]
EMBED_NAMES = [f"CNN_{i}" for i in range(1024)]
FEATURE_SETS = {
    "densenet_chex_scores": META_NAMES + SCORE_NAMES,
    "densenet_chex_combined": META_NAMES + SCORE_NAMES + EMBED_NAMES,
}

def load_densenet(device):
    import torchxrayvision as xrv
    model = xrv.models.DenseNet(weights=WEIGHTS)
    model.requires_grad_(False)
    return model.eval().to(device)

def prepare_image(image):
    image = image.convert("L")
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    image = image.crop((left, top, left + side, top + side))
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy((pixels * 2048.0 - 1024.0)[None])

def extract_features(model, images, device):
    batch = torch.stack([prepare_image(img) for img in images]).to(device)
    indices = [list(model.pathologies).index(name) for name in PATHOLOGIES]
    with torch.inference_mode():
        embeddings = model.features2(batch)
        scores = torch.sigmoid(model.classifier(embeddings))[:, indices]
        result = torch.cat([scores, embeddings], dim=1).cpu().numpy().astype(np.float32)
    if not np.isfinite(result).all() or result.shape[1] != len(SCORE_NAMES) + len(EMBED_NAMES):
        raise ValueError("Unexpected DenseNet features.")
    return result
