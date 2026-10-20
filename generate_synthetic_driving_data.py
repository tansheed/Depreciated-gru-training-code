"""
Generate synthetic speed/steering time series for a first LSTM prototype.
Creates synthetic_driving_data.csv and synthetic_lstm_windows.npz.
Synthetic data is for pipeline testing only, not real-world validation.
"""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
dt = 0.5
window_size = 40  # 20 seconds at 0.5-second sampling
n_trips = 100
trip_seconds = 120
raw_parts, windows, labels, trip_ids = [], [], [], []

def smooth_noise(n, scale, width=9):
    noise = rng.normal(0, scale, n)
    return np.convolve(noise, np.ones(width) / width, mode="same")

n = int(trip_seconds / dt) + 1
times = np.arange(n) * dt

for trip_no in range(1, n_trips + 1):
    trip_id = f"TRIP_{trip_no:03d}"
    speed = rng.uniform(35, 65) + smooth_noise(n, 5, 13)
    speed += 2 * np.sin(np.linspace(0, rng.uniform(1, 3) * np.pi, n))
    steering = smooth_noise(n, 5, 11)
    steering += 4 * np.sin(np.linspace(0, rng.uniform(1, 4) * np.pi, n))
    row_label = np.zeros(n, dtype=np.int64)

    for _ in range(int(rng.integers(2, 6))):
        duration = int(rng.integers(8, 25))
        start = int(rng.integers(10, n - duration - 10))
        end = start + duration
        row_label[start:end] = 1
        pattern = int(rng.integers(0, 3))
        t = np.arange(duration)
        if pattern in (0, 2):
            steering[start:end] += rng.choice([-1, 1]) * (
                18 * np.sin(2 * np.pi * t / max(4, duration // 2))
                + rng.normal(0, 4, duration)
            )
        if pattern in (1, 2):
            speed[start:end] += np.linspace(0, rng.uniform(15, 30), duration)
            speed[start:end] += rng.normal(0, 3, duration)

    speed = np.clip(speed, 5, 130)
    steering = np.clip(steering, -45, 45)
    df = pd.DataFrame({
        "timestamp": times,
        "vehicle_id": trip_id,
        "vehicle_speed": np.round(speed, 2),
        "steering_angle": np.round(steering, 2),
        "label": row_label
    })
    raw_parts.append(df)

    values = df[["vehicle_speed", "steering_angle"]].to_numpy(dtype=np.float32)
    row_labels = df["label"].to_numpy(dtype=np.int64)
    for s in range(0, len(df) - window_size + 1):
        e = s + window_size
        windows.append(values[s:e])
        labels.append(int(row_labels[s:e].mean() >= 0.25))
        trip_ids.append(trip_id)

raw = pd.concat(raw_parts, ignore_index=True)
raw.to_csv("synthetic_driving_data.csv", index=False)
X = np.stack(windows).astype(np.float32)
y = np.asarray(labels, dtype=np.int64)
np.savez_compressed("synthetic_lstm_windows.npz", X=X, y=y, trip_ids=np.asarray(trip_ids))

print("Created synthetic_driving_data.csv")
print("Created synthetic_lstm_windows.npz")
print("Raw rows:", len(raw), "| Trips:", raw["vehicle_id"].nunique())
print("LSTM input shape:", X.shape, "(windows, 40 observations, 2 features)")
print("Window labels (0=normal, 1=rash):")
print(pd.Series(y).value_counts().sort_index())
print("Reminder: split train/test by trip_id to avoid overlapping-window leakage.")
