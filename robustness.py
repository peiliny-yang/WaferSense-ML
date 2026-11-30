import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
from features import extract_features


def add_noise(wafer, noise_level, rng):
    # Create a flattened copy of the wafer
    noisy_wafer = wafer.flatten()

    # Find all valid die positions
    valid_indices = np.flatnonzero(noisy_wafer)

    # Calculate the number of dies to change
    num_changes = int(len(valid_indices) * noise_level)

    # Randomly select dies
    selected_indices = rng.choice(
        valid_indices,
        size=num_changes,
        replace=False
    )

    # Flip the selected die values
    for i in selected_indices:
        noisy_wafer[i] = 3 - noisy_wafer[i]

    # Restore the original wafer shape
    return noisy_wafer.reshape(wafer.shape)


def evaluate_noise(model, test_wafers, y_test,
                   feature_columns, noise_level, seed):

    # Create a random number generator
    rng = np.random.default_rng(seed)

    # Store the features of noisy wafers
    feature_rows = []

    for wafer_map in test_wafers:
        noisy = add_noise(wafer_map, noise_level, rng)
        features = extract_features(noisy)
        feature_rows.append(features)

    # Create the feature DataFrame
    noisy_X = pd.DataFrame(
        feature_rows,
        index=test_wafers.index,
        columns=feature_columns
    )

    # Make predictions
    predictions = model.predict(noisy_X)

    # Calculate evaluation scores
    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test, predictions, average="macro"
    )

    return accuracy, macro_f1


def run_robustness_experiment(model, test_wafers,
                              y_test, feature_columns):

    # Define experimental settings
    noise_levels = [0, 0.01, 0.05, 0.10, 0.15]
    seeds = [42, 43, 44]

    results = []

    # Check that wafer maps and labels are aligned
    assert test_wafers.index.equals(y_test.index)

    # Calculate the original scores once
    original_accuracy, original_f1 = evaluate_noise(
        model, test_wafers, y_test,
        feature_columns, 0, 42
    )

    # Run repeated experiments
    for seed in seeds:
        for level in noise_levels:

            if level == 0:
                accuracy = original_accuracy
                macro_f1 = original_f1
            else:
                accuracy, macro_f1 = evaluate_noise(
                    model, test_wafers, y_test,
                    feature_columns, level, seed
                )

            results.append({
                "seed": seed,
                "noise_level": level,
                "accuracy": accuracy,
                "macro_f1": macro_f1
            })

            print(f"Seed: {seed}, "
                  f"Noise: {level:.0%}, "
                  f"Accuracy: {accuracy:.4f}, "
                  f"Macro F1: {macro_f1:.4f}")

    return pd.DataFrame(results)


def summarize_results(repeated_df):
    # Calculate the mean and standard deviation
    summary_df = repeated_df.groupby("noise_level").agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        f1_mean=("macro_f1", "mean"),
        f1_std=("macro_f1", "std")
    )

    return summary_df.reset_index()


def plot_robustness_curve(repeated_df):
    # Select the first experiment
    robustness_df = repeated_df[
        repeated_df["seed"] == 42
    ].sort_values("noise_level")

    plt.figure(figsize=(8, 5))

    plt.plot(
        robustness_df["noise_level"] * 100,
        robustness_df["accuracy"],
        marker="o",
        label="Accuracy"
    )

    plt.plot(
        robustness_df["noise_level"] * 100,
        robustness_df["macro_f1"],
        marker="s",
        label="Macro F1"
    )

    plt.xlabel("Noise Level (%)")
    plt.ylabel("Score")
    plt.title("Random Forest Robustness under Noise")

    plt.xticks([0, 1, 5, 10, 15])
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    os.makedirs("results", exist_ok=True)

    plt.savefig(
        "results/robustness_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def plot_robustness_errorbar(summary_df):
    # Create the figure
    plt.figure(figsize=(9, 5))

    # Plot accuracy with error bars
    plt.errorbar(
        summary_df["noise_level"] * 100,
        summary_df["accuracy_mean"],
        yerr=summary_df["accuracy_std"],
        marker="o",
        capsize=5,
        label="Accuracy"
    )

    # Plot macro F1 with error bars
    plt.errorbar(
        summary_df["noise_level"] * 100,
        summary_df["f1_mean"],
        yerr=summary_df["f1_std"],
        marker="s",
        capsize=5,
        label="Macro F1"
    )

    plt.xlabel("Noise Level (%)")
    plt.ylabel("Score")
    plt.title("Random Forest Robustness (Mean ± SD)")

    plt.xticks([0, 1, 5, 10, 15])
    plt.ylim(0.6, 1.0)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    os.makedirs("results", exist_ok=True)

    plt.savefig(
        "results/robustness_errorbar.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()