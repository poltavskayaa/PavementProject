from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class PavementDataset(Dataset):
    def __init__(self, root, split, size=256):
        self.root = Path(root)
        self.split = split
        self.size = size

        self.images_dir = self.root / split / "images"
        self.masks_dir = self.root / split / "masks"

        self.images = sorted(self.images_dir.glob("*.jpg"))

        if not self.images:
            self.images = sorted(self.images_dir.glob("*.JPG"))

        self.samples = []

        for image_path in self.images:
            mask_path = self.masks_dir / (image_path.stem + ".png")

            if mask_path.exists():
                self.samples.append((image_path, mask_path))

        if not self.samples:
            raise ValueError(f"Не найдены пары изображений и масок: {split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)

        image = image.resize(
            (self.size, self.size),
            Image.Resampling.BILINEAR
        )

        mask = mask.resize(
            (self.size, self.size),
            Image.Resampling.NEAREST
        )

        image = np.array(image, dtype=np.float32) / 255.0
        mask = np.array(mask, dtype=np.int64)

        image = torch.from_numpy(image).permute(2, 0, 1)
        mask = torch.from_numpy(mask)

        return image, mask
