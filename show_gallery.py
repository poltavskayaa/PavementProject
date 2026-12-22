from pathlib import Path
import random
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Пути к данным
data_path = Path("PavementDamagesG-7")
images_path = data_path / "IMAGES"
masks_path = data_path / "MASKS_LABELS"

# Цвет в палитре соответствует номеру класса в маске.
palette = np.array([
    (0, 0, 0), (250, 50, 83), (61, 245, 61), (42, 125, 209),
    (245, 147, 49), (115, 51, 128), (250, 250, 55),
], dtype=np.uint8)

# Собираем фотографии, для которых есть маски
pairs = []

for image_file in images_path.glob("*.jpg"):
    mask_file = masks_path / (image_file.stem + ".png")

    if mask_file.exists():
        pairs.append((image_file, mask_file))

# Выбираем 30 случайных фотографий
random.seed(42)
samples = random.sample(pairs, min(30, len(pairs)))

# Создаём общую галерею
fig, axes = plt.subplots(6, 5, figsize=(20, 22))
axes = axes.flatten()

for ax, (image_file, mask_file) in zip(axes, samples):

    # Загружаем фотографию
    image = np.array(Image.open(image_file).convert("RGB"))

    # Загружаем числовую маску
    mask = np.array(Image.open(mask_file))

    # Создаём цветную маску
    color_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)

    for label, color in enumerate(palette):
        color_mask[mask == label] = color

    # Накладываем маску на фотографию
    overlay = (
        image * 0.6 + color_mask * 0.4
    ).astype(np.uint8)

    # Показываем результат
    ax.imshow(overlay)
    ax.set_title(image_file.stem, fontsize=8)
    ax.axis("off")

fig.suptitle(
    "Примеры фотографий PavementDamagesG-7 с масками",
    fontsize=16
)

fig.tight_layout()

# Сохраняем галерею
fig.savefig("gallery_30.png", dpi=150, bbox_inches="tight")

plt.show()

print("Показано фотографий:", len(samples))
print("Галерея сохранена в gallery_30.png")
