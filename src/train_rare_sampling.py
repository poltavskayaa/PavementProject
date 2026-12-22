from training import train


if __name__ == "__main__":
    train("results/weighted_rare_sampling_3epochs", weighted=True, rare_sampling=True)
