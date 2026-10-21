
"""
Generate expanded synthetic speed/steering time series for an LSTM.
Creates:
  synthetic_driving_data.csv
  synthetic_lstm_windows.npz

Synthetic data is for pipeline testing, not real-world validation.
"""

import numpy as np
import pandas as pd
from pathlib import Path

# Reproducibility
rng = np.random.default_rng(42)

# Configuration
dt = 0.5
window_size = 40             # 20 seconds at 0.5-second sampling
n_trips = 1000                # Increased from 100 to 500 to 1000
trip_seconds = 120

OUTPUT_DIR = Path.cwd()
raw_parts = []
window_parts = []
label_parts = []
trip_id_parts = []


def smooth_noise(n, scale, width=9):
    noise = rng.normal(0, scale, n)
    return np.convolve(
        noise, np.ones(width) / width, mode="same"
    )


n = int(trip_seconds / dt) + 1
times = np.arange(n) * dt

for trip_no in range(1, n_trips + 1):

    trip_id = f"TRIP_{trip_no:04d}"

    # Generate normal driving
    speed = rng.uniform(35, 65) + smooth_noise(n, 5, 13)
    speed += 2 * np.sin(
        np.linspace(0, rng.uniform(1, 3) * np.pi, n)
    )

    steering = smooth_noise(n, 5, 11)
    steering += 4 * np.sin(
        np.linspace(0, rng.uniform(1, 4) * np.pi, n)
    )

    row_label = np.zeros(n, dtype=np.int64)

    # Generate rash-driving events
    for _ in range(int(rng.integers(2, 6))):

        duration = int(rng.integers(8, 25))
        start = int(rng.integers(10, n - duration - 10))
        end = start + duration

        row_label[start:end] = 1

        pattern = int(rng.integers(0, 3))
        t = np.arange(duration)

        # Irregular steering / lane-change-like behavior
        if pattern in (0, 2):
            steering[start:end] += rng.choice([-1, 1]) * (
                18 * np.sin(
                    2 * np.pi * t / max(4, duration // 2)
                )
                + rng.normal(0, 4, duration)
            )

        # Rapid acceleration and speed fluctuations
        if pattern in (1, 2):
            speed[start:end] += np.linspace(
                0, rng.uniform(15, 30), duration
            )
            speed[start:end] += rng.normal(0, 3, duration)

    speed = np.clip(speed, 5, 130)
    steering = np.clip(steering, -45, 45)

    # Raw time-series data
    df = pd.DataFrame({
        "timestamp": times,
        "vehicle_id": trip_id,
        "vehicle_speed": np.round(speed, 2),
        "steering_angle": np.round(steering, 2),
        "label": row_label
    })

    raw_parts.append(df)

    # Convert this trip into overlapping LSTM windows
    values = df[
        ["vehicle_speed", "steering_angle"]
    ].to_numpy(dtype=np.float32)

    row_labels = df["label"].to_numpy(dtype=np.int64)

    # Shape: (windows in this trip, 40, 2)
    trip_windows = np.stack([
        values[s:s + window_size]
        for s in range(len(df) - window_size + 1)
    ])

    # Mark a window anomalous when >=25% of its rows are anomalous
    trip_labels = np.array([
        int(row_labels[s:s + window_size].mean() >= 0.25)
        for s in range(len(df) - window_size + 1)
    ], dtype=np.int64)

    window_parts.append(trip_windows)
    label_parts.append(trip_labels)

    trip_id_parts.append(
        np.full(len(trip_labels), trip_id, dtype=f"<U{len(trip_id)}")
    )

    if trip_no % 50 == 0:
        print(f"Generated {trip_no}/{n_trips} trips")


# Combine all trips
raw = pd.concat(raw_parts, ignore_index=True)

X = np.concatenate(window_parts, axis=0).astype(np.float32)
y = np.concatenate(label_parts).astype(np.int64)
trip_ids = np.concatenate(trip_id_parts)

# Save both files expected by train_lstm.py
csv_path = OUTPUT_DIR / "synthetic_driving_data.csv"
npz_path = OUTPUT_DIR / "synthetic_lstm_windows.npz"

raw.to_csv(csv_path, index=False)

np.savez_compressed(
    npz_path,
    X=X,
    y=y,
    trip_ids=trip_ids
)

print("\nGeneration complete.")
print("CSV:", csv_path)
print("NPZ:", npz_path)
print("Raw rows:", len(raw))
print("Trips:", raw["vehicle_id"].nunique())
print("Window shape:", X.shape)
print("Labels:", dict(zip(
    *np.unique(y, return_counts=True)
)))
print("Windows per trip:", len(X) // n_trips)
print("\nExpected keys in NPZ:", ["X", "y", "trip_ids"])
print("Reminder: split train/test by trip_id.")
