"""
Visualize normal vs rash-driving windows from synthetic_lstm_windows.npz.

Expected NPZ:
  X        shape (samples, timesteps, 3)
  y        labels: 0 = normal, 1 = rash
  trip_ids optional
Feature order:
  X[:, :, 0] = vehicle_speed
  X[:, :, 1] = heading_sin
  X[:, :, 2] = heading_cos

Run:
  python visualize_heading_windows.py
  python visualize_heading_windows.py --npz Datasets/synthetic_lstm_windows.npz
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def circular_heading_change_deg(heading_deg):
    """Signed shortest angular change between consecutive headings, in degrees."""
    radians = np.deg2rad(heading_deg)
    delta = np.diff(radians)
    wrapped_delta = np.arctan2(np.sin(delta), np.cos(delta))
    return np.rad2deg(wrapped_delta)


def approximate_trajectory(speed, heading_deg, dt=0.5):
    """
    Reconstruct a relative path from speed and heading.
    Assumes SUMO-style heading: 0 degrees points north, 90 east.
    This is an illustrative reconstruction, not the original XY trajectory.
    """
    theta = np.deg2rad(heading_deg)
    dx = speed * np.sin(theta) * dt
    dy = speed * np.cos(theta) * dt
    x = np.concatenate([[0.0], np.cumsum(dx)])
    y = np.concatenate([[0.0], np.cumsum(dy)])
    return x, y


def load_dataset(path):
    data = np.load(path, allow_pickle=False)
    required = {"X", "y"}
    missing = required - set(data.files)
    if missing:
        raise KeyError(f"Missing required arrays {missing}. Found: {data.files}")

    X = data["X"]
    y = np.asarray(data["y"]).reshape(-1)

    print("Arrays found:", data.files)
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    if "trip_ids" in data.files:
        print("trip_ids shape:", data["trip_ids"].shape)

    if X.ndim != 3:
        raise ValueError(f"Expected X to be 3-D (samples, timesteps, features), got {X.shape}")
    if X.shape[2] < 3:
        raise ValueError(
            "Expected at least 3 features in order [speed, heading_sin, heading_cos]. "
            f"Got {X.shape[2]} features."
        )
    if len(y) != len(X):
        raise ValueError(f"Number of labels ({len(y)}) doesn't match windows ({len(X)}).")

    return X, y


def choose_example_indices(y):
    normal = np.flatnonzero(y == 0)
    rash = np.flatnonzero(y == 1)
    if len(normal) == 0 or len(rash) == 0:
        raise ValueError(
            f"Need both labels 0 and 1. Counts: normal={len(normal)}, rash={len(rash)}"
        )
    # Pick the first available example of each class for reproducibility.
    return int(normal[0]), int(rash[0]), normal, rash


def plot_comparison(X, y, normal_idx, rash_idx, out_dir, dt):
    out_dir.mkdir(parents=True, exist_ok=True)
    examples = [
        (normal_idx, "Normal driving (label 0)"),
        (rash_idx, "Rash driving (label 1)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("Heading-angle dataset: normal vs rash-driving examples", fontsize=15)

    for row, (idx, title) in enumerate(examples):
        window = X[idx]
        speed = window[:, 0]
        heading_sin = window[:, 1]
        heading_cos = window[:, 2]

        # Reconstruct angle from its sine and cosine encoding.
        heading_deg = np.mod(
            np.rad2deg(np.arctan2(heading_sin, heading_cos)), 360.0
        )
        delta_heading = circular_heading_change_deg(heading_deg)

        t = np.arange(len(speed)) * dt
        t_delta = t[1:]

        # 1. Speed
        axes[row, 0].plot(t, speed)
        axes[row, 0].set_title(f"{title}\nVehicle speed")
        axes[row, 0].set_xlabel("Time (s)")
        axes[row, 0].set_ylabel("Speed (dataset units)")
        axes[row, 0].grid(True, alpha=0.3)

        # 2. Heading angle. This may jump at 0/360 because it is displayed in degrees.
        axes[row, 1].plot(t, heading_deg, marker=".", markersize=3)
        axes[row, 1].set_title("Heading angle (reconstructed)")
        axes[row, 1].set_xlabel("Time (s)")
        axes[row, 1].set_ylabel("Heading (degrees)")
        axes[row, 1].set_ylim(0, 360)
        axes[row, 1].grid(True, alpha=0.3)

        # 3. Circular, signed change avoids false spikes at the 0/360 boundary.
        axes[row, 2].plot(t_delta, delta_heading, marker=".", markersize=3)
        axes[row, 2].axhline(0, linewidth=0.8)
        axes[row, 2].set_title("Change in heading per time step")
        axes[row, 2].set_xlabel("Time (s)")
        axes[row, 2].set_ylabel("Heading change (degrees / step)")
        axes[row, 2].grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    comparison_path = out_dir / "normal_vs_rash_heading_comparison.png"
    fig.savefig(comparison_path, dpi=160, bbox_inches="tight")
    print("Saved:", comparison_path)
    plt.show()

    # Separate trajectory illustration for the same two windows.
    fig, ax = plt.subplots(figsize=(8, 7))
    for idx, title in examples:
        window = X[idx]
        speed = window[:, 0]
        heading_deg = np.mod(
            np.rad2deg(np.arctan2(window[:, 1], window[:, 2])), 360.0
        )
        x, y_path = approximate_trajectory(speed, heading_deg, dt=dt)
        ax.plot(x, y_path, marker=".", markersize=3, label=title)
        ax.scatter(x[0], y_path[0], marker="o", s=45)
        ax.scatter(x[-1], y_path[-1], marker="x", s=55)

    ax.set_title("Approximate paths reconstructed from speed + heading")
    ax.set_xlabel("Relative X")
    ax.set_ylabel("Relative Y")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    trajectory_path = out_dir / "normal_vs_rash_approx_trajectories.png"
    fig.savefig(trajectory_path, dpi=160, bbox_inches="tight")
    print("Saved:", trajectory_path)
    plt.show()

    # Plot class counts for context.
    classes, counts = np.unique(y, return_counts=True)
    names = ["Normal (0)" if c == 0 else "Rash (1)" if c == 1 else f"Label {c}"
             for c in classes]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(names, counts)
    ax.set_title("Window-label distribution")
    ax.set_ylabel("Number of windows")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    counts_path = out_dir / "window_label_distribution.png"
    fig.savefig(counts_path, dpi=160, bbox_inches="tight")
    print("Saved:", counts_path)
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--npz",
        default="Datasets/synthetic_lstm_windows.npz",
        help="Path to synthetic_lstm_windows.npz",
    )
    parser.add_argument(
        "--out",
        default="heading_visualizations",
        help="Folder to save PNG plots",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=0.5,
        help="Time between samples in seconds (your dataset uses 0.5 s)",
    )
    parser.add_argument(
        "--normal-index",
        type=int,
        default=None,
        help="Optional specific window index for a normal example",
    )
    parser.add_argument(
        "--rash-index",
        type=int,
        default=None,
        help="Optional specific window index for a rash example",
    )
    args = parser.parse_args()

    X, labels = load_dataset(args.npz)
    first_normal, first_rash, normal_ids, rash_ids = choose_example_indices(labels)

    normal_idx = first_normal if args.normal_index is None else args.normal_index
    rash_idx = first_rash if args.rash_index is None else args.rash_index

    for idx, expected_label, name in [
        (normal_idx, 0, "normal"),
        (rash_idx, 1, "rash"),
    ]:
        if idx < 0 or idx >= len(labels):
            raise IndexError(f"{name} index {idx} is outside 0..{len(labels)-1}")
        if labels[idx] != expected_label:
            raise ValueError(
                f"Selected {name} index {idx} has label {labels[idx]}, "
                f"but expected {expected_label}. Choose another index."
            )

    print(f"Normal windows: {len(normal_ids)}; rash windows: {len(rash_ids)}")
    print(f"Visualizing normal index {normal_idx} and rash index {rash_idx}")
    plot_comparison(X, labels, normal_idx, rash_idx, Path(args.out), args.dt)


if __name__ == "__main__":
    main()
