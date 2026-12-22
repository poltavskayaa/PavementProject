from random import Random

from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from dataset import PavementDataset
from training import train


# Параметры фиксируются до начала обучения.
FLIP_PROBABILITY = 0.5
SCALE_RANGE = (0.9, 1.1)
BRIGHTNESS_RANGE = (0.8, 1.2)
CONTRAST_RANGE = (0.8, 1.2)
BLUR_PROBABILITY = 0.2


class AugmentedTrainDataset(PavementDataset):
    def __init__(self, root, split, size):
        super().__init__(root, split, size)
        self.rng = Random(42)

    def __getitem__(self, index):
        image, mask = super().__getitem__(index)
        if self.rng.random() < FLIP_PROBABILITY:
            image = image.flip((-1,))
            mask = mask.flip((-1,))

        side = round(self.size * self.rng.uniform(*SCALE_RANGE))
        image = TF.resize(image, [side, side], InterpolationMode.BILINEAR, antialias=True)
        mask = TF.resize(mask.unsqueeze(0), [side, side], InterpolationMode.NEAREST_EXACT)
        # При уменьшении дополняем края ближайшим пикселем, при увеличении берём центр.
        missing = max(0, self.size - side)
        if missing:
            left = missing // 2
            padding = [left, left, missing - left, missing - left]
            image = TF.pad(image, padding, padding_mode="edge")
            mask = TF.pad(mask, padding, padding_mode="edge")
        image = TF.center_crop(image, [self.size, self.size])
        mask = TF.center_crop(mask, [self.size, self.size]).squeeze(0)

        image = TF.adjust_brightness(image, self.rng.uniform(*BRIGHTNESS_RANGE))
        image = TF.adjust_contrast(image, self.rng.uniform(*CONTRAST_RANGE))
        if self.rng.random() < BLUR_PROBABILITY:
            image = TF.gaussian_blur(image, [3, 3], [0.8, 0.8])
        return image, mask


def main():
    train(
        "results/weighted_augmentation_3epochs",
        weighted=True,
        train_dataset_type=AugmentedTrainDataset,
    )


if __name__ == "__main__":
    main()
