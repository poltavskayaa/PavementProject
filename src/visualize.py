from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Папки с данными
data_path = Path("PavementDamagesG-7")
images_path = data_path / "IMAGES"
masks_path = data_path / "ANOTATION"

# Выбираем первую фотографию
image_file = sorted(images_path.glob("*.jpg"))[0]

# Находим соответствующую маску
mask_file = masks_path / (image_file.stem + ".png")

# Открываем фотографию и маску
image = Image.open(image_file).convert("RGB")
mask = Image.open(mask_file).convert("RGB")

# Переводим изображения в массивы
image_array = np.array(image)
mask_array = np.array(mask)


# Список классов и их цветов
classes = {
    "Crack": (250, 50, 83),
    "Alligator cracking": (61, 245, 61),
    "Pothole": (42, 125, 209),
    "Pavement marking": (245, 147, 49),
    "Drains": (115, 51, 128),
    "Patching": (250, 250, 55),
    "Background": (0, 0, 0)
}

print("\nКоличество пикселей каждого класса:")

for name, color in classes.items():
    count = np.sum(np.all(mask_array == color, axis=2))
    print(name, ":", count)


# Проверяем размеры
print("Фотография:", image_array.shape)
print("Маска:", mask_array.shape)
print("Цвета в маске:", np.unique(
    mask_array.reshape(-1, 3), axis=0
))

# Создаём наложение маски на фотографию
overlay = image_array.copy()

# Прозрачность маски
alpha = 0.5

# Находим все пиксели, которые не относятся к фону
damage = np.any(mask_array != [0, 0, 0], axis=2)

overlay[damage] = (
    image_array[damage] * (1 - alpha)
    + mask_array[damage] * alpha
).astype(np.uint8)

# Показываем результаты
plt.figure(figsize=(16, 6))

plt.subplot(1, 3, 1)
plt.imshow(image_array)
plt.title("Original image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(mask_array)
plt.title("Annotation mask")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(overlay)
plt.title("Overlay")
plt.axis("off")

plt.tight_layout()
plt.show()
