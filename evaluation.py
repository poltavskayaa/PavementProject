"""Оценка сохранённой модели на тестовой выборке."""

from math import isnan

import torch
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation

from dataset import PavementDataset
from segmentation import (
    CLASSES, IMAGE_SIZE, NUM_CLASSES, SPLIT_DIR, get_device,
    normalization_tensors, segmentation_logits,
)


EXPECTED_TEST_IMAGES = 137


@torch.inference_mode()
def confusion_matrix(model, loader, device):
    mean, std = normalization_tensors(device)
    matrix = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64)
    for images, masks in loader:
        targets = masks.reshape(-1)
        if targets.min().item() < 0 or targets.max().item() >= NUM_CLASSES:
            raise ValueError("В тестовой маске найдена метка вне диапазона 0–6.")

        logits = segmentation_logits(model, images, masks.shape[-2:], mean, std)
        predictions = logits.argmax(dim=1).cpu().reshape(-1)
        # Строка матрицы — эталонный класс, столбец — предсказанный.
        indices = targets * NUM_CLASSES + predictions
        matrix += torch.bincount(indices, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)
    return matrix


def print_metrics(matrix, include_background_mean):
    total_pixels = matrix.sum().item()
    intersection = matrix.diag()
    union = matrix.sum(dim=1) + matrix.sum(dim=0) - intersection
    # Для класса без эталонных и предсказанных пикселей 0/0 даёт NaN.
    iou = intersection.double() / union.double()
    print(f"Учтено пикселей: {total_pixels}")
    print("\nIoU по классам")
    for name, score in zip(CLASSES, iou.tolist()):
        value = "не определён" if isnan(score) else f"{score:.2%}"
        print(f"{name}: {value}")

    print()
    if include_background_mean:
        print(f"mIoU с фоном: {iou.nanmean().item():.2%}")
    print(f"mIoU без фона: {iou[1:].nanmean().item():.2%}")
    print(f"Pixel Accuracy: {intersection.sum().item() / total_pixels:.2%}")
    print("\nМатрица ошибок (строки — эталон, столбцы — прогноз, порядок классов выше)")
    for row in matrix.tolist():
        print(*row)


def evaluate(model_dir, *, include_background_mean=False, local_files_only=False):
    device = get_device()
    dataset = PavementDataset(SPLIT_DIR, "test", size=IMAGE_SIZE)
    if len(dataset) != EXPECTED_TEST_IMAGES:
        raise ValueError(f"Ожидалось {EXPECTED_TEST_IMAGES} тестовых пар, найдено {len(dataset)}.")

    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    model = SegformerForSemanticSegmentation.from_pretrained(
        model_dir, local_files_only=local_files_only,
    ).to(device).eval()
    if model.config.num_labels != NUM_CLASSES:
        raise ValueError(f"В сохранённой модели {model.config.num_labels} классов.")

    print(f"Устройство: {device}")
    print(f"Тестовых изображений: {len(dataset)}")
    matrix = confusion_matrix(model, loader, device)
    expected_pixels = EXPECTED_TEST_IMAGES * IMAGE_SIZE**2
    total_pixels = matrix.sum().item()
    if total_pixels != expected_pixels:
        raise ValueError(f"Учтено {total_pixels} пикселей, ожидалось {expected_pixels}.")
    print_metrics(matrix, include_background_mean)
