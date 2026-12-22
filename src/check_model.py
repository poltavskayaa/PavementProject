import torch
from transformers import SegformerForSemanticSegmentation

# Названия наших классов
classes = [
    "Background",
    "Crack",
    "Alligator cracking",
    "Pothole",
    "Pavement marking",
    "Drains",
    "Patching"
]

# Выбираем устройство
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Загружаем предобученную SegFormer-B0
model = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512",
    num_labels=7,
    ignore_mismatched_sizes=True
)

# Переносим модель на MPS
model = model.to(device)

print("Модель успешно загружена!")
print("Устройство:", device)
print("Количество классов:", model.config.num_labels)

print("\nНаши классы:")
for i, name in enumerate(classes):
    print(i, "-", name)

# Проверяем прямой проход модели
model.eval()

x = torch.randn(1, 3, 256, 256).to(device)

with torch.no_grad():
    output = model(pixel_values=x)

print("\nРазмер входного изображения:", x.shape)
print("Размер выходной маски:", output.logits.shape)
