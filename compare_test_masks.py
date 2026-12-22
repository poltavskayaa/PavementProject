"""Сравнение четырёх обученных моделей на одном наборе тестовых снимков."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

from dataset import PavementDataset


NAMES = ("Фон", "Трещины", "Сетка трещин", "Выбоины", "Дорожная разметка",
         "Водостоки", "Заплаты")
COLORS = np.array([(0, 0, 0), (250, 50, 83), (61, 245, 61), (42, 125, 209),
                   (245, 147, 49), (115, 51, 128), (250, 250, 55)], dtype=np.uint8)
MODELS = {
    "Базовая": "baseline",
    "С весами": "weighted_ce_3epochs",
    "С весами и аугментацией": "weighted_augmentation_3epochs",
    "С весами и повтором": "weighted_rare_sampling_3epochs",
}
SIZE = 256
RESULTS = Path("results")
OUTPUT = RESULTS / "qualitative_comparison"


def select_examples(dataset):
    # Отбор зависит только от эталонной маски. Порядок файлов у загрузчика фиксирован.
    counts = []
    for _, path in dataset.samples:
        with Image.open(path) as mask:
            labels = np.asarray(mask.resize((SIZE, SIZE), Image.Resampling.NEAREST))
        if labels.ndim != 2 or labels.min() < 0 or labels.max() >= len(NAMES):
            raise ValueError(f"Некорректная маска: {path}")
        counts.append(np.bincount(labels.ravel(), minlength=len(NAMES)))
    counts = np.asarray(counts)
    selected = list(np.flatnonzero(counts[:, 5:].sum(axis=1) > 0))
    # Для каждого из остальных объектов добавляем пример с типичной площадью и с большой.
    for cls in range(1, 5):
        candidates = [i for i in range(len(dataset)) if i not in selected and counts[i, cls] > 0]
        if len(candidates) < 2:
            raise ValueError(f"Мало отдельных примеров класса «{NAMES[cls]}»")
        median = np.median(counts[candidates, cls])
        typical = min(candidates, key=lambda i: abs(counts[i, cls] - median))
        selected.append(typical)
        candidates.remove(typical)
        selected.append(max(candidates, key=lambda i: counts[i, cls]))
    background = np.flatnonzero(counts[:, 1:].sum(axis=1) == 0)
    if len(background):
        selected.append(background[0])
    return selected


def make_panel(path, image, target, predictions):
    fig, axes = plt.subplots(2, 3, figsize=(7.8, 6.05))
    fig.subplots_adjust(left=.025, right=.975, bottom=.13, top=.955, hspace=.16, wspace=.06)
    panels = [("Фотография", image.permute(1, 2, 0).numpy()), ("Эталон", COLORS[target])]
    panels.extend((name, COLORS[mask]) for name, mask in predictions.items())
    for ax, (title, pixels) in zip(axes.flat, panels):
        ax.imshow(pixels, interpolation="nearest")
        ax.set_title(title, fontsize=11, pad=3)
        ax.axis("off")
    legend = [Patch(facecolor=rgb / 255, edgecolor="#555555", linewidth=.4, label=name)
              for name, rgb in zip(NAMES, COLORS)]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False,
               handlelength=1, columnspacing=1.25, fontsize=9.5)
    fig.savefig(path, dpi=185, facecolor="white")
    plt.close(fig)


@torch.inference_mode()
def main():
    dataset = PavementDataset("PavementDamagesG-7/DATA_SPLIT", "test", size=SIZE)
    if len(dataset) != 137:
        raise ValueError(f"Ожидалось 137 тестовых пар, найдено {len(dataset)}")
    selected = select_examples(dataset)
    samples = [dataset[i] for i in selected]
    predictions = [{} for _ in samples]
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    print(f"Устройство: {device}. Отобрано тестовых снимков: {len(samples)}")
    for name, folder in MODELS.items():
        model = SegformerForSemanticSegmentation.from_pretrained(
            RESULTS / folder, local_files_only=True
        ).to(device).eval()
        if model.config.num_labels != len(NAMES):
            raise ValueError(f"Проверь число классов у модели «{name}»")
        for (image, target), result in zip(samples, predictions):
            inputs = (image.unsqueeze(0).to(device) - mean) / std
            logits = model(pixel_values=inputs).logits
            logits = F.interpolate(logits, size=target.shape, mode="bilinear", align_corners=False)
            result[name] = logits[0].argmax(dim=0).cpu().numpy().astype(np.uint8)
        print(f"Получены прогнозы: {name}")
        del model

    OUTPUT.mkdir(parents=True, exist_ok=True)
    stats = []
    for number, (i, (image, mask), result) in enumerate(zip(selected, samples, predictions), 1):
        target = mask.numpy()
        photo = dataset.samples[i][0].name
        filename = f"{number:02d}_{Path(photo).stem}.png"
        make_panel(OUTPUT / filename, image, target, result)
        for name, pred in result.items():
            matrix = np.bincount((len(NAMES) * target + pred).ravel(),
                                 minlength=len(NAMES)**2).reshape(len(NAMES), len(NAMES))
            for cls, label in enumerate(NAMES):
                hit = int(matrix[cls, cls])
                missed = int(matrix[cls].sum()) - hit
                extra = int(matrix[:, cls].sum()) - hit
                stats.append((filename, photo, name, label, hit, missed, extra))
    with (OUTPUT / "pixels.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Панель", "Фотография", "Модель", "Класс", "Верно, пикс.",
                         "Пропущено, пикс.", "Лишние, пикс."))
        writer.writerows(stats)
    print(f"Готово. Сохранено сравнений: {len(samples)}")
    print(f"Папка с рисунками и pixels.csv: {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()
