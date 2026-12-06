"""Image patch classifier (ResNet18) with a Grad-CAM visualization."""
from __future__ import annotations

import base64
import threading
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

RACINE = Path(__file__).resolve().parent.parent
CHECKPOINT = RACINE / "modele" / "breast_fnac_resnet18.pt"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
DEVICE_NAME = "cpu"
_LOCK = threading.Lock()
_MODEL = None
_SETTINGS = None


class ModeleImageIndisponible(RuntimeError):
    pass


def _charger():
    global _MODEL, _SETTINGS
    if _MODEL is not None:
        return _MODEL, _SETTINGS
    if not CHECKPOINT.is_file():
        raise ModeleImageIndisponible(f"Checkpoint image introuvable : {CHECKPOINT}")
    try:
        import torch
        from torch import nn
        from torchvision import models
    except ImportError as exc:
        raise ModeleImageIndisponible(
            "Le modèle image nécessite PyTorch, torchvision et Pillow. "
            "Relancez lancer.bat pour installer les dépendances."
        ) from exc

    checkpoint = torch.load(CHECKPOINT, map_location=DEVICE_NAME, weights_only=True)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    _SETTINGS = {
        "size": int(checkpoint["image_size"]),
        "mean": np.asarray(checkpoint["imagenet_mean"], dtype=np.float32),
        "std": np.asarray(checkpoint["imagenet_std"], dtype=np.float32),
        "threshold": float(checkpoint.get("threshold", 0.5)),
    }
    _MODEL = model
    return _MODEL, _SETTINGS


def etat():
    try:
        _, settings = _charger()
        return {"disponible": True, "architecture": "ResNet18", "taille": settings["size"], "appareil": DEVICE_NAME}
    except ModeleImageIndisponible as exc:
        return {"disponible": False, "erreur": str(exc)}


def _decoder(raw: bytes) -> Image.Image:
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("Choisissez une image de moins de 10 Mo.")
    try:
        with Image.open(BytesIO(raw)) as source:
            if source.format not in {"PNG", "JPEG", "WEBP"}:
                raise ValueError("Formats acceptés : PNG, JPG ou WEBP.")
            if source.width * source.height > 50_000_000:
                raise ValueError("Image trop grande. Importez un patch de cellule recadré.")
            source.load()
            return source.convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Le fichier envoyé ne peut pas être lu comme une image.") from exc


def _overlay(image: Image.Image, cam, size: int) -> str:
    square = ImageOps.contain(image, (size, size), method=Image.Resampling.BICUBIC)
    left, top = (size - square.width) // 2, (size - square.height) // 2
    values = cam[top:top + square.height, left:left + square.width]
    preview = ImageOps.contain(image, (800, 800), method=Image.Resampling.BICUBIC)
    values = np.asarray(Image.fromarray(np.uint8(np.clip(values, 0, 1) * 255)).resize(
        preview.size, Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    red = np.clip(1.5 - np.abs(4 * values - 3), 0, 1)
    green = np.clip(1.5 - np.abs(4 * values - 2), 0, 1)
    blue = np.clip(1.5 - np.abs(4 * values - 1), 0, 1)
    heat = np.stack((red, green, blue), axis=-1)
    base = np.asarray(preview, dtype=np.float32) / 255.0
    alpha = (0.12 + 0.42 * values)[..., None]
    output = BytesIO()
    Image.fromarray(np.uint8(np.clip((1 - alpha) * base + alpha * heat, 0, 1) * 255)).save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def predire(raw: bytes):
    import torch
    import torch.nn.functional as F

    image = _decoder(raw)
    model, cfg = _charger()
    size = cfg["size"]
    contained = ImageOps.contain(image, (size, size), method=Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(contained, ((size - contained.width) // 2, (size - contained.height) // 2))
    values = (np.asarray(canvas, dtype=np.float32) / 255.0 - cfg["mean"]) / cfg["std"]
    tensor = torch.from_numpy(values.transpose(2, 0, 1).copy()).unsqueeze(0)
    tensor.requires_grad_(True)
    captured = {}

    def capture(_module, _inputs, output):
        captured["activation"] = output
        output.register_hook(lambda gradient: captured.__setitem__("gradient", gradient))

    with _LOCK:
        model.zero_grad(set_to_none=True)
        handle = model.layer4[-1].register_forward_hook(capture)
        try:
            logits = model(tensor)
            probability = float(torch.sigmoid(logits.detach()).item())
            positive = probability >= cfg["threshold"]
            (logits if positive else -logits).backward()
            activation = captured["activation"].detach()[0]
            gradient = captured["gradient"].detach()[0]
        finally:
            handle.remove()
            model.zero_grad(set_to_none=True)

    weights = gradient.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * activation).sum(dim=0))
    cam = F.interpolate(cam[None, None], size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    lo, hi = cam.min(), cam.max()
    cam = (cam - lo) / (hi - lo) if float(hi - lo) > 1e-8 else torch.zeros_like(cam)
    return {
        "label": "malignant" if positive else "benign",
        "probability_malignant": probability,
        "probability_benign": 1.0 - probability,
        "threshold": cfg["threshold"],
        "image_size": size,
        "prediction_level": "patch",
        "gradcam_overlay": _overlay(image, cam.cpu().numpy(), size),
        "warning": "Résultat expérimental sur un patch ; ce n’est pas un diagnostic médical.",
    }
