from pathlib import Path
from PIL import Image
import numpy as np

root = Path("PavementDamagesG-7/DATA_SPLIT")

classes = {
    0: "Background",
    1: "Crack",
    2: "Alligator cracking",
    3: "Pothole",
    4: "Pavement marking",
    5: "Drains",
    6: "Patching"
}

for split in ["train", "val", "test"]:
    masks_dir = root / split / "masks"

    pixel_counts = np.zeros(7, dtype=np.int64)

    for path in masks_dir.glob("*.png"):
        mask = np.array(Image.open(path))

        for i in range(7):
            pixel_counts[i] += np.sum(mask == i)

    print(f"\n{split.upper()}")

    for i, name in classes.items():
        print(f"{i} - {name}: {pixel_counts[i]} пикселей")
