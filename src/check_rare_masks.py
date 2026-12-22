from pathlib import Path

import numpy as np
from PIL import Image

classes = {5: "Водостоки", 6: "Заплаты"}
for split in ("train", "val"):
    paths = sorted((Path("PavementDamagesG-7/DATA_SPLIT") / split / "masks").glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"Маски {split} не найдены")
    print(f"\n{split}: {len(paths)} масок")
    sizes = {label: [] for label in classes}
    for path in paths:
        with Image.open(path) as mask:
            large = np.asarray(mask)
            small = np.asarray(mask.resize((256, 256), Image.Resampling.NEAREST))
        for label in classes:
            if np.any(large == label):
                sizes[label].append(int(np.count_nonzero(small == label)))
    for label, name in classes.items():
        counts = sizes[label]
        print(f"{name}: снимков до уменьшения {len(counts)}, "
              f"после — {sum(n > 0 for n in counts)}.")
        if counts:
            print(f"Пикселей класса на исходно размеченном снимке после уменьшения: "
                  f"минимум {min(counts)}, медиана {np.median(counts):g}, максимум {max(counts)}.")
