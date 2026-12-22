from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

from dataset import PavementDataset


dataset = PavementDataset("PavementDamagesG-7/DATA_SPLIT", "test", size=256)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = SegformerForSemanticSegmentation.from_pretrained(
    "results/weighted_rare_sampling_3epochs"
).to(device).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
labels = {5: "Водосток", 6: "Заплата"}
examples = {}
output = Path("results/rare_examples")
output.mkdir(parents=True, exist_ok=True)

# Берём первый по имени снимок каждого класса до просмотра прогнозов.
with torch.inference_mode():
    for index in sorted(range(len(dataset)), key=lambda i: dataset.samples[i][0].name):
        image, mask = dataset[index]
        selected = [k for k in labels if k not in examples and (mask == k).any()]
        if not selected:
            continue
        inputs = (image.unsqueeze(0).to(device) - mean) / std
        logits = model(pixel_values=inputs).logits
        logits = F.interpolate(logits, size=mask.shape, mode="bilinear", align_corners=False)
        prediction = logits.argmax(dim=1)[0].cpu()
        for k in selected:
            target = mask == k
            found = prediction == k
            iou = (target & found).sum().item() / (target | found).sum().item()
            name = dataset.samples[index][0].stem
            fig, axes = plt.subplots(1, 3, figsize=(9, 3.6), layout="constrained")
            axes[0].imshow(image.permute(1, 2, 0))
            for ax, region in zip(axes[1:], (target, found)):
                ax.imshow(region, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            for ax, title in zip(axes, ("Снимок", "Эталон", "Прогноз модели")):
                ax.set_title(title)
                ax.axis("off")
            fig.suptitle(f"{labels[k]} · IoU на этом снимке {iou:.1%}")
            path = output / f"class_{k}_{name}.png"
            fig.savefig(path, dpi=180)
            plt.close(fig)
            examples[k] = path
            print(f"{labels[k]}: {path}")
        if len(examples) == len(labels):
            break
if len(examples) != len(labels):
    raise ValueError("В тестовых масках не найдены все выбранные классы.")
