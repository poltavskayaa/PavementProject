"""Общие настройки и подготовка изображений для SegFormer."""

import torch
import torch.nn.functional as F


CLASSES = (
    "Background", "Crack", "Alligator cracking", "Pothole",
    "Pavement marking", "Drains", "Patching",
)
NUM_CLASSES = len(CLASSES)
IMAGE_SIZE = 256
SPLIT_DIR = "PavementDamagesG-7/DATA_SPLIT"


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def normalization_tensors(device):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return mean, std


def segmentation_logits(model, images, mask_size, mean, std):
    images = (images.to(mean.device) - mean) / std
    logits = model(pixel_values=images).logits
    return F.interpolate(logits, size=mask_size, mode="bilinear", align_corners=False)
