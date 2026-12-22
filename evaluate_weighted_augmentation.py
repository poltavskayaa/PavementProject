from evaluation import evaluate


if __name__ == "__main__":
    evaluate("results/weighted_augmentation_3epochs", include_background_mean=True, local_files_only=True)
