from fl.data import load_center

for rate in [0.0, 0.1, 0.2, 0.4]:
    train, val, test = load_center(
        center=0,
        seed=42,
        noise_rate=rate,
        noise_seed=100
    )

    X_train, y_train = train
    X_val, y_val = val
    X_test, y_test = test

    print(f"\nNoise rate: {rate}")
    print(f"Training samples: {len(y_train)}")
    print(f"Validation samples: {len(y_val)}")
    print(f"Test samples: {len(y_test)}")
    print(f"Training positive rate: {y_train.mean():.3f}")
    print(f"Validation positive rate: {y_val.mean():.3f}")
    print(f"Test positive rate: {y_test.mean():.3f}")