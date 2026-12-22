import torch
import transformers

from transformers import (
    SegformerForSemanticSegmentation,
    SegformerImageProcessor
)

print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)

if torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print("Устройство:", device)

print("SegFormer доступен!")
print("ImageProcessor доступен!")
