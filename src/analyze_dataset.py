
from pathlib import Path
import numpy as np
from PIL import Image

# Папка с масками
masks_path = Path("PavementDamagesG-7/ANOTATION")

# Названия классов и их цвета
classes = {
    "Crack": (250, 50, 83),
    "Alligator cracking": (61, 245, 61),
    "Pothole": (42, 125, 209),
    "Pavement marking": (245, 147, 49),
    "Drains": (115, 51, 128),
    "Patching": (250, 250, 55)
}

# Общая статистика
pixel_counts = {name: 0 for name in classes}
image_counts = {name: 0 for name in classes}

masks = list(masks_path.glob("*.png"))

# Перебираем все маски
for mask_file in masks:
    mask = np.array(Image.open(mask_file).convert("RGB"))

    for name, color in classes.items():
        count = np.sum(np.all(mask == color, axis=2))

        pixel_counts[name] += count

        if count > 0:
            image_counts[name] += 1

# Выводим результаты
print("Всего масок:", len(masks))

print("\nСтатистика по классам:")

for name in classes:
    print("\n", name)
    print("Пикселей:", pixel_counts[name])
    print("Фотографий:", image_counts[name])
