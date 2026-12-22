from torch.utils.data import DataLoader
from dataset import PavementDataset

train_dataset = PavementDataset("PavementDamagesG-7/DATA_SPLIT", "train")
val_dataset = PavementDataset("PavementDamagesG-7/DATA_SPLIT", "val")
test_dataset = PavementDataset("PavementDamagesG-7/DATA_SPLIT", "test")

print("Train:", len(train_dataset))
print("Validation:", len(val_dataset))
print("Test:", len(test_dataset))

image, mask = train_dataset[0]

print("\nРазмер изображения:", image.shape)
print("Размер маски:", mask.shape)

print("\nУникальные классы в маске:")
print(mask.unique())

loader = DataLoader(
    train_dataset,
    batch_size=1,
    shuffle=True,
    num_workers=0
)

images, masks = next(iter(loader))

print("\nРазмер батча изображений:", images.shape)
print("Размер батча масок:", masks.shape)
