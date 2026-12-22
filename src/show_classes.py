from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Пути к папкам
data_path = Path("PavementDamagesG-7")
images_path = data_path / "IMAGES"
masks_path = data_path / "ANOTATION"

# Названия классов и их цвета
classes = {
    "Crack": (250, 50, 83),
    "Alligator cracking": (61, 245, 61),
    "Pothole": (42, 125, 209),
    "Pavement marking": (245, 147, 49),
    "Drains": (115, 51, 128),
    "Patching": (250, 250, 55)
}

# Ищем наиболее наглядный пример каждого класса
examples = {}

for name, color in classes.items():
    best_count = 0
    best_file = None

    for mask_file in masks_path.glob("*.png"):
        mask = np.array(
            Image.open(mask_file).convert("RGB")
        )

        count = np.sum(np.all(mask == color, axis=2))

        if count > best_count:
            best_count = count
            best_file = mask_file

    if best_file is not None:
        examples[name] = (best_file, best_count)

# Создаём окно с результатами
fig, axes = plt.subplots(6, 3, figsize=(18, 24))

for i, (name, color) in enumerate(classes.items()):

    if name not in examples:
        print("Класс не найден:", name)
        continue

    mask_file, count = examples[name]

    # Находим фотографию с таким же именем
    image_file = images_path / (mask_file.stem + ".jpg")

    if not image_file.exists():
        print("Не найдена фотография:", image_file.name)
        continue

    # Загружаем изображение и маску
    image = np.array(
        Image.open(image_file).convert("RGB")
    )

    mask = np.array(
        Image.open(mask_file).convert("RGB")
    )

    # Создаём наложение
    overlay = image.copy()

    damage = np.any(mask != [0, 0, 0], axis=2)

    overlay[damage] = (
        image[damage] * 0.5
        + mask[damage] * 0.5
    ).astype(np.uint8)

    # Выводим три изображения
    axes[i, 0].imshow(image)
    axes[i, 0].set_ylabel(name, fontsize=12)
    axes[i, 0].set_title("Original")

    axes[i, 1].imshow(mask)
    axes[i, 1].set_title("Mask")

    axes[i, 2].imshow(overlay)
    axes[i, 2].set_title("Overlay")

    for j in range(3):
        axes[i, j].axis("off")

    print(name, "-", image_file.name)
    print("Количество пикселей:", count)
plt.savefig("all_classes.png", dpi=150, bbox_inches="tight")
plt.tight_layout()
plt.show()
