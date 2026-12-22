from pathlib import Path

# Путь к папке с датасетом
data_path = Path("PavementDamagesG-7")

images_path = data_path / "IMAGES"
masks_path = data_path / "ANOTATION"

# Получаем список фотографий и масок
images = list(images_path.glob("*.jpg"))
masks = list(masks_path.glob("*.png"))

print("Количество фотографий:", len(images))
print("Количество масок:", len(masks))

# Проверяем соответствие файлов
matched = 0
missing = []

for image in images:
    mask = masks_path / (image.stem + ".png")

    if mask.exists():
        matched += 1
    else:
        missing.append(image.name)

print("\nНайдено пар:", matched)
print("Нет масок:", len(missing))

if missing:
    print("\nФотографии без масок:")
    for name in missing[:10]:
        print(name)
else:
    print("\nДля всех фотографий найдены маски!")
