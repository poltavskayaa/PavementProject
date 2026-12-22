"""Обучение SegFormer-B0 на дорожных снимках."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import SegformerForSemanticSegmentation

from dataset import PavementDataset
from segmentation import (
    CLASSES, IMAGE_SIZE, NUM_CLASSES, SPLIT_DIR, get_device,
    normalization_tensors, segmentation_logits,
)


EPOCHS = 3
BATCH_SIZE = 1
LEARNING_RATE = 0.00005
SEED = 42


def count_training_pixels(dataset):
    """По одной строке на маску, по одному столбцу на класс."""
    counts = np.zeros((len(dataset), NUM_CLASSES), dtype=np.int64)
    for index, (_, path) in enumerate(dataset.samples):
        with Image.open(path) as mask:
            labels = np.asarray(mask.resize((dataset.size, dataset.size), Image.Resampling.NEAREST))
        if labels.ndim != 2 or labels.min() < 0 or labels.max() >= NUM_CLASSES:
            raise ValueError(f"Некорректные метки в маске {path}")
        counts[index] = np.bincount(labels.ravel(), minlength=NUM_CLASSES)

    totals = counts.sum(axis=0)
    if totals.sum() != len(dataset) * dataset.size**2 or (totals == 0).any():
        raise ValueError(f"Проверь частоты классов: {totals.tolist()}")
    return counts


def make_rare_sampler(counts):
    # Столбцы 5 и 6 соответствуют водостокам и заплатам.
    has_rare_class = (counts[:, 5] > 0) | (counts[:, 6] > 0)
    sample_weights = np.where(has_rare_class, 4.0, 1.0)
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=len(counts), replacement=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    print("Снимков с водостоками или заплатами:", int(has_rare_class.sum()))
    print("Примеров за эпоху:", len(sampler))
    return sampler


def run_epoch(model, loader, criterion, mean, std, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0

    with torch.set_grad_enabled(training):
        for images, masks in loader:
            masks = masks.to(mean.device)
            if training:
                optimizer.zero_grad()
            logits = segmentation_logits(model, images, masks.shape[-2:], mean, std)
            loss = criterion(logits, masks)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item()

    return total_loss / len(loader)


def train(output_dir, *, weighted=False, rare_sampling=False, train_dataset_type=PavementDataset):
    output_dir = Path(output_dir)
    if weighted:
        if output_dir.exists():
            raise FileExistsError(f"Папка {output_dir} уже существует. Выбери новое имя OUTPUT_DIR.")
        torch.manual_seed(SEED)

    device = get_device()
    print("Устройство:", device)
    train_dataset = train_dataset_type(SPLIT_DIR, "train", size=IMAGE_SIZE)
    val_dataset = PavementDataset(SPLIT_DIR, "val", size=IMAGE_SIZE)

    class_weights = None
    sampler = None
    if weighted:
        counts = count_training_pixels(train_dataset)
        if rare_sampling:
            sampler = make_rare_sampler(counts)
        totals = counts.sum(axis=0)
        class_weights = torch.tensor(
            np.sqrt(totals[0] / totals), dtype=torch.float32, device=device
        )
        print("Пиксели и веса классов:")
        for name, count, weight in zip(CLASSES, totals, class_weights.tolist()):
            print(f"{name}: {count} пикселей, вес {weight:.4f}")

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=sampler is None, sampler=sampler,
    )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    mean, std = normalization_tensors(device)
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b0-finetuned-ade-512-512",
        num_labels=NUM_CLASSES, ignore_mismatched_sizes=True,
    ).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    best_val_loss = float("inf")

    train_label = "Weighted train loss" if weighted else "Train loss"
    val_label = "Weighted validation loss" if weighted else "Validation loss"
    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(model, train_loader, criterion, mean, std, optimizer)
        val_loss = run_epoch(model, val_loader, criterion, mean, std)
        print(f"\nЭпоха {epoch}/{EPOCHS}")
        print(f"{train_label}: {train_loss:.4f}")
        print(f"{val_label}: {val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(output_dir)
            print(f"Лучшая модель сохранена в {output_dir}" if weighted else "Лучшая модель сохранена!")

    print("\nОбучение завершено!")
    best_label = "weighted validation loss" if weighted else "Validation loss"
    print(f"Лучшая {best_label}:", best_val_loss)
