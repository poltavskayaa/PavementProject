from pathlib import Path
import numpy as np
from PIL import Image

# Путь к разделённому датасету
data_path = Path("PavementDamagesG-7/DATA_SPLIT")

# Названия классов
classes = {
    0: "Background",
    1: "Crack",
    2: "Alligator cracking",
    3: "Pothole",
    4: "Pavement marking",
    5: "Drains",
    6: "Patching"
}

splits = ["train", "val", "test"]

# Проверяем каждую выборку
for split in splits:

    masks_path = data_path / split / "masks"
    images_path = data_path / split / "images"

    masks = list(masks_path.glob("*.png"))
    images = list(images_path.glob("*.jpg"))

    print("\n" + "=" * 45)
    print("ВЫБОРКА:", split.upper())
    print("=" * 45)

    print("Фотографий:", len(images))
    print("Масок:", len(masks))

    print("\nРаспределение классов:")

    print(f"{'Класс':<25} {'Фотографий':>12} {'Пикселей':>15}")

    for label, name in classes.items():

        image_count = 0
        pixel_count = 0

        for mask_file in masks:

            mask = np.array(
                Image.open(mask_file)
            )

            count = np.sum(mask == label)

            pixel_count += count

            if count > 0:
                image_count += 1

        print(
            f"{name:<25} "
            f"{image_count:>12} "
            f"{pixel_count:>15}"
        )

    # Проверяем соответствие фотографий и масок
    missing = []

    for image_file in images:
        mask_file = masks_path / (image_file.stem + ".png")

        if not mask_file.exists():
            missing.append(image_file.name)

    print("\nФотографий без масок:", len(missing))

    if missing:
        print("Примеры:", missing[:5])

print("\nПроверка завершена!")
