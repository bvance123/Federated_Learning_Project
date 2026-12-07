
"""Data loading and preprocessing for FLamby Fed-Heart-Disease. Also includes noise injection for training labels.

Owner: JJ
"""

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from flamby.datasets.fed_heart_disease import HeartDiseaseRaw


# FLamby center indices: 0 Cleveland, 1 Hungary, 2 Switzerland, 3 Long Beach VA
CENTERS = [0, 1, 2, 3]


def add_label_noise(y, noise_rate, seed=42):
    """Randomly flip binary labels with probability noise_rate.

    Args:
        y: Original binary labels (NumPy array or Torch tensor).
        noise_rate: Probability of flipping each label, between 0 and 1.
        seed: Random seed for reproducibility.

    Returns:
        noisy_y: Noisy labels as a Torch tensor.
        num_flipped: Number of labels that were flipped.
    """
    if not 0.0 <= noise_rate <= 1.0:
        raise ValueError(
            f"noise_rate must be between 0 and 1, got {noise_rate}"
        )

    # Convert labels to a NumPy array.
    if isinstance(y, torch.Tensor):
        y_np = y.detach().cpu().numpy().copy()
    else:
        y_np = np.asarray(y).copy()

    # Generate reproducible random flips.
    rng = np.random.default_rng(seed)
    num_to_flip = int(round(noise_rate * len(y_np)))

    flip_indices = rng.choice(
        len(y_np),
        size=num_to_flip,
        replace=False
    )

    flip_mask = np.zeros(len(y_np), dtype=bool)
    flip_mask[flip_indices] = True

    # Flip binary labels: 0 -> 1 and 1 -> 0.
    y_np[flip_mask] = 1 - y_np[flip_mask]

    return torch.as_tensor(y_np, dtype=torch.float32), int(flip_mask.sum())


def load_center(center, seed, noise_rate=0.0, noise_seed=None):
    """Return (train, val, test) for one hospital.

    Each of train, val and test is a tuple (X, y):
      X: torch.float32 tensor, shape [n, 13], scaled with THIS hospital's
         training statistics only.
      y: torch.float32 tensor, shape [n], values 0 or 1.

    Args:
        center: Hospital index (0, 1, 2, or 3).
        seed: Random seed used for the train/validation split.
        noise_rate: Probability of flipping training labels.
                    Defaults to 0.0 (no noise).
        noise_seed: Random seed for label noise. If None, uses seed.

    Validation is carved from FLamby's training split using 'seed'.
    FLamby's original test split is preserved.
    Only training labels receive noise. Validation and test labels
    remain unchanged.
    """
    if center not in CENTERS:
        raise ValueError(f"center must be one of {CENTERS}, got {center}")

    if not 0.0 <= noise_rate <= 1.0:
        raise ValueError(
            f"noise_rate must be between 0 and 1, got {noise_rate}"
        )

    if noise_seed is None:
        noise_seed = seed

    # Keep FLamby's preprocessing but perform our own normalization
    # after carving out validation.
    dataset = HeartDiseaseRaw(normalize=False)

    # Select this center's existing train and test samples.
    train_idx = [
        i for i in range(len(dataset))
        if dataset.centers[i] == center and dataset.sets[i] == "train"
    ]
    test_idx = [
        i for i in range(len(dataset))
        if dataset.centers[i] == center and dataset.sets[i] == "test"
    ]

    if not train_idx or not test_idx:
        raise ValueError(f"No train or test data found for center {center}")

    # Convert the selected samples into tensors.
    X_all = torch.stack(dataset.features)
    y_all = dataset.labels.reshape(-1).to(torch.float32)

    X_trainval = X_all[train_idx]
    y_trainval = y_all[train_idx]
    X_test = X_all[test_idx]
    y_test = y_all[test_idx]

    # Use stratification when every class has enough examples.
    _, class_counts = torch.unique(y_trainval, return_counts=True)
    stratify = (
        y_trainval.numpy()
        if len(class_counts) > 1 and class_counts.min().item() >= 2
        else None
    )

    train_positions, val_positions = train_test_split(
        np.arange(len(train_idx)),
        test_size=0.2,
        random_state=seed,
        shuffle=True,
        stratify=stratify,
    )

    X_train = X_trainval[train_positions]
    y_train = y_trainval[train_positions]
    X_val = X_trainval[val_positions]
    y_val = y_trainval[val_positions]

    # Fit standardization statistics on the model-training subset only.
    mean = X_train.mean(dim=0)
    std = X_train.std(dim=0, unbiased=False)

    # Avoid division by zero for constant features.
    std = torch.where(std > 1e-9, std, torch.ones_like(std))

    # Apply the same training statistics to all three splits.
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    # Apply label noise ONLY to the training labels.
    y_train, num_flipped = add_label_noise(
        y_train,
        noise_rate=noise_rate,
        seed=noise_seed,
    )

    if noise_rate > 0:
        actual_rate = num_flipped / len(y_train)
        print(
            f"Center {center}: "
            f"{num_flipped}/{len(y_train)} labels flipped "
            f"({actual_rate:.1%}, requested {noise_rate:.1%})"
        )

    return (
        (X_train.to(torch.float32), y_train.to(torch.float32)),
        (X_val.to(torch.float32), y_val.to(torch.float32)),
        (X_test.to(torch.float32), y_test.to(torch.float32)),
    )
