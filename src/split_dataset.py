
from pathlib import Path
import random
import shutil
import numpy as np
from PIL import Image

# Пути к данным
data_path = Path("PavementDamagesG-7")
images_path = data_path / "IMAGES"
masks_path = data_path / "MASKS_LABELS"
output_path = data_path / "DATA_SPLIT"

random.seed(42)

# Названия классов
class_names = {
    0: "Background",
    1: "Crack",
    2: "Alligator cracking",
    3: "Pothole",
    4: "Pavement marking",
    5: "Drains",
    6: "Patching"
}

# Доли выборок
ratios = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15
}

# Собираем фотографии и маски в группы
groups = {}

for image_file in images_path.glob("*.jpg"):
    mask_file = masks_path / (image_file.stem + ".png")

    if not mask_file.exists():
        print("Нет маски:", image_file.name)
        continue

    group_name = image_file.stem

    # Объединяем файлы с окончаниями _d и _i
    if group_name.endswith("_d") or group_name.endswith("_i"):
        group_name = group_name[:-2]

    if group_name not in groups:
        groups[group_name] = []

    groups[group_name].append((image_file, mask_file))


# Для каждой группы считаем количество фотографий
# с каждым классом
group_info = {}

for group_name, files in groups.items():
    class_counts = {label: 0 for label in class_names}

    for image_file, mask_file in files:
        mask = np.array(Image.open(mask_file))

        for label in np.unique(mask):
            label = int(label)

            if label in class_counts and label != 0:
                class_counts[label] += 1

    group_info[group_name] = {
        "files": files,
        "size": len(files),
        "classes": class_counts
    }


# Общее количество фотографий и классов
total_images = sum(
    group["size"] for group in group_info.values()
)

total_classes = {
    label: sum(
        group["classes"][label]
        for group in group_info.values()
    )
    for label in class_names if label != 0
}

# Сначала распределяем группы с редкими классами
group_names = list(group_info.keys())

def rarity(group_name):
    score = 0

    for label, count in group_info[group_name]["classes"].items():
        if count > 0 and total_classes[label] > 0:
            score += 1 / total_classes[label]

    return score

random.shuffle(group_names)
group_names.sort(key=rarity, reverse=True)


# Создаём пустые выборки
splits = {
    "train": [],
    "val": [],
    "test": []
}

split_images = {name: 0 for name in ratios}

split_classes = {
    name: {label: 0 for label in total_classes}
    for name in ratios
}

processed_images = 0
processed_classes = {
    label: 0 for label in total_classes
}


# Распределяем группы с учётом размеров и классов
for group_name in group_names:
    group = group_info[group_name]

    best_split = None
    best_score = float("inf")

    for split_name in ratios:

        # Временно добавляем группу
        split_images[split_name] += group["size"]

        for label in total_classes:
            split_classes[split_name][label] += group["classes"][label]

        new_processed = processed_images + group["size"]

        new_processed_classes = {
            label: processed_classes[label] + group["classes"][label]
            for label in total_classes
        }

        # Оцениваем отклонение от желаемого распределения
        score = 0

        for name, part in ratios.items():
            expected_images = new_processed * part

            score += (
                (split_images[name] - expected_images)
                / max(total_images, 1)
            ) ** 2

            for label in total_classes:
                expected_class = new_processed_classes[label] * part

                score += (
                    (split_classes[name][label] - expected_class)
                    / max(total_classes[label], 1)
                ) ** 2

        # Запоминаем лучший вариант
        if score < best_score:
            best_score = score
            best_split = split_name

        # Убираем временное добавление
        split_images[split_name] -= group["size"]

        for label in total_classes:
            split_classes[split_name][label] -= group["classes"][label]

    # Добавляем группу в выбранную выборку
    splits[best_split].append(group_name)

    split_images[best_split] += group["size"]

    for label in total_classes:
        split_classes[best_split][label] += group["classes"][label]

    processed_images += group["size"]

    for label in total_classes:
        processed_classes[label] += group["classes"][label]


# Удаляем старое разделение
if output_path.exists():
    shutil.rmtree(output_path)


# Копируем фотографии и маски
for split_name, group_names in splits.items():

    image_output = output_path / split_name / "images"
    mask_output = output_path / split_name / "masks"

    image_output.mkdir(parents=True)
    mask_output.mkdir(parents=True)

    for group_name in group_names:
        for image_file, mask_file in group_info[group_name]["files"]:
            shutil.copy2(image_file, image_output / image_file.name)
            shutil.copy2(mask_file, mask_output / mask_file.name)


# Выводим результаты
for split_name in ratios:

    print("\n" + "=" * 45)
    print("ВЫБОРКА:", split_name.upper())
    print("=" * 45)

    print("Фотографий:", split_images[split_name])
    print("Групп:", len(splits[split_name]))

    print("\nРаспределение классов:")

    for label in total_classes:
        print(
            class_names[label] + ":",
            split_classes[split_name][label]
        )

print("\nРазделение завершено!")
