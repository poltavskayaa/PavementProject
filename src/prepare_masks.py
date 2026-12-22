from pathlib import Path
import numpy as np
from PIL import Image

# Путь к исходным маскам
data_path = Path("PavementDamagesG-7")
masks_path = data_path / "ANOTATION"

# Папка для новых числовых масок
output_path = data_path / "MASKS_LABELS"
output_path.mkdir(exist_ok=True)

# Соответствие цветов числовым меткам
classes = {
    (0, 0, 0): 0,
    (250, 50, 83): 1,
    (61, 245, 61): 2,
    (42, 125, 209): 3,
    (245, 147, 49): 4,
    (115, 51, 128): 5,
    (250, 250, 55): 6
}

# Названия классов
names = {
    0: "Background",
    1: "Crack",
    2: "Alligator cracking",
    3: "Pothole",
    4: "Pavement marking",
    5: "Drains",
    6: "Patching"
}

masks = list(masks_path.glob("*.png"))

total_pixels = np.zeros(7, dtype=np.int64)
unknown_colors = set()

print("Всего исходных масок:", len(masks))

for mask_file in masks:
    # Загружаем цветную маску
    mask = np.array(
        Image.open(mask_file).convert("RGB")
    )

    # Создаём пустую числовую маску
    labels = np.zeros(mask.shape[:2], dtype=np.uint8)

    # Заменяем каждый цвет его числовой меткой
    for color, label in classes.items():
        pixels = np.all(mask == color, axis=2)
        labels[pixels] = label
        total_pixels[label] += np.sum(pixels)

    # Проверяем наличие неизвестных цветов
    colors = np.unique(
        mask.reshape(-1, 3), axis=0
    )

    for color in colors:
        color_tuple = tuple(color)
        if color_tuple not in classes:
            unknown_colors.add(color_tuple)

    # Сохраняем числовую маску
    output_file = output_path / mask_file.name
    Image.fromarray(labels).save(output_file)

print("\nПреобразование завершено!")
print("Создано масок:", len(list(output_path.glob("*.png"))))

print("\nКоличество пикселей по классам:")

for label, name in names.items():
    print(name, ":", total_pixels[label])

print("\nНеизвестные цвета:", unknown_colors)

if unknown_colors:
    print("ВНИМАНИЕ: найдены цвета, которые не входят в таблицу!")
else:
    print("Все цвета успешно преобразованы.")
