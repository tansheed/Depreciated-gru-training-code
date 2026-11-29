
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Configuration
# ============================================================

SEED = 42

N_TRIPS = 500
TRIP_SECONDS = 120
DT = 0.5

WINDOW_SIZE = 40
WINDOW_RASH_THRESHOLD = 0.25

OUTPUT_DIR = Path(".")

CSV_FILE = OUTPUT_DIR / "synthetic_driving_data3.csv"
NPZ_FILE = OUTPUT_DIR / "synthetic_lstm_windows3.npz"

rng = np.random.default_rng(SEED)


# ============================================================
# Generate one synthetic driving session
# ============================================================

def generate_trip(trip_number):
    """
    Generate one synthetic vehicle trip.

    Features:
        vehicle_speed : speed in m/s
        heading_angle : heading in degrees
        x_position    : simulated X coordinate in metres
        y_position    : simulated Y coordinate in metres
        label         : 0 = Normal, 1 = Rash

    Rash behavior is represented by excessive speed variation
    and irregular heading changes.
    """

    n_samples = int(TRIP_SECONDS / DT) + 1

    time = np.arange(n_samples) * DT

    # --------------------------------------------------------
    # Normal driving speed and heading
    # --------------------------------------------------------

    base_speed = rng.uniform(8.0, 16.0)

    speed = np.zeros(n_samples)
    heading = np.zeros(n_samples)
    labels = np.zeros(n_samples, dtype=np.int64)

    speed[0] = base_speed
    heading[0] = rng.uniform(-10.0, 10.0)

    # Slowly changing driving conditions
    speed_noise = rng.normal(0, 0.20, n_samples)
    heading_noise = rng.normal(0, 0.35, n_samples)

    for i in range(1, n_samples):
        speed[i] = (
            speed[i - 1]
            + 0.08 * (base_speed - speed[i - 1])
            + speed_noise[i]
        )

        speed[i] = np.clip(speed[i], 2.0, 22.0)

        heading[i] = (
            heading[i - 1]
            + heading_noise[i]
        )

    # --------------------------------------------------------
    # Introduce rash-driving episodes
    # --------------------------------------------------------

    # Some sessions contain no rash-driving episode.
    # Others contain one or more episodes.
    n_episodes = rng.choice(
        [0, 1, 2, 3],
        p=[0.15, 0.45, 0.30, 0.10]
    )

    for _ in range(n_episodes):

        start = rng.integers(
            low=10,
            high=n_samples - 30
        )

        duration = int(
            rng.uniform(8.0, 22.0) / DT
        )

        end = min(start + duration, n_samples)

        episode = np.arange(end - start)
        episode_time = episode * DT

        # Rash behavior: aggressive speed changes
        speed[start:end] += (
            rng.uniform(3.0, 7.0)
            + 2.5 * np.sin(episode_time * 1.4)
            + rng.normal(0, 0.8, end - start)
        )

        # Rash behavior: irregular heading changes
        heading[start:end] += (
            9.0 * np.sin(episode_time * 1.8)
            + np.cumsum(
                rng.normal(0, 1.8, end - start)
            )
        )

        labels[start:end] = 1

    speed = np.clip(speed, 0.0, 35.0)

    # --------------------------------------------------------
    # Simulated position from speed and heading
    # --------------------------------------------------------

    heading_rad = np.deg2rad(heading)

    x_position = np.zeros(n_samples)
    y_position = np.zeros(n_samples)

    for i in range(1, n_samples):
        x_position[i] = (
            x_position[i - 1]
            + speed[i] * np.cos(heading_rad[i]) * DT
        )

        y_position[i] = (
            y_position[i - 1]
            + speed[i] * np.sin(heading_rad[i]) * DT
        )

    vehicle_id = f"vehicle_{trip_number:04d}"

    return pd.DataFrame({
        "timestamp": time,
        "seconds_elapsed": time,
        "vehicle_id": vehicle_id,
        "x_position": x_position,
        "y_position": y_position,
        "vehicle_speed": speed,
        "heading_angle": heading,
        "label": labels,
    })


# ============================================================
# Generate all sessions
# ============================================================

def generate_dataset():
    print("Generating synthetic driving sessions...")

    trips = [
        generate_trip(i)
        for i in range(N_TRIPS)
    ]

    df = pd.concat(trips, ignore_index=True)

    df.to_csv(CSV_FILE, index=False)

    print(f"CSV saved: {CSV_FILE.resolve()}")
    print(f"Total raw rows: {len(df):,}")

    return df


# ============================================================
# Create sliding windows for sequence models
# ============================================================

def create_windows(df):
    """
    Create fixed-length windows independently for each vehicle.

    X shape: (number_of_windows, WINDOW_SIZE, 3)
    y shape: (number_of_windows,)
    trip_ids shape: (number_of_windows,)

    Features:
        0: vehicle_speed
        1: sin(heading_angle)
        2: cos(heading_angle)
    """

    all_X = []
    all_y = []
    all_trip_ids = []

    for vehicle_id, trip in df.groupby(
        "vehicle_id", sort=True
    ):
        trip = trip.sort_values("timestamp")

        speed = trip["vehicle_speed"].to_numpy(
            dtype=np.float32
        )

        heading_rad = np.deg2rad(
            trip["heading_angle"].to_numpy(
                dtype=np.float32
            )
        )

        # Circular encoding avoids the 359°/0° discontinuity.
        features = np.column_stack([
            speed,
            np.sin(heading_rad),
            np.cos(heading_rad),
        ]).astype(np.float32)

        row_labels = trip["label"].to_numpy(
            dtype=np.int64
        )

        for start in range(
            len(trip) - WINDOW_SIZE + 1
        ):
            end = start + WINDOW_SIZE

            window = features[start:end]
            window_labels = row_labels[start:end]

            # Label the window rash if at least 25% of
            # its observations are labeled as rash.
            rash_fraction = window_labels.mean()

            window_label = int(
                rash_fraction >= WINDOW_RASH_THRESHOLD
            )

            all_X.append(window)
            all_y.append(window_label)

            # Keep the vehicle/session identifier so that
            # windows can be split by session during training.
            all_trip_ids.append(vehicle_id)

    X = np.asarray(all_X, dtype=np.float32)
    y = np.asarray(all_y, dtype=np.int64)
    trip_ids = np.asarray(all_trip_ids)

    np.savez_compressed(
        NPZ_FILE,
        X=X,
        y=y,
        trip_ids=trip_ids,
    )

    print(f"\nNPZ saved: {NPZ_FILE.resolve()}")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"trip_ids shape: {trip_ids.shape}")

    return X, y, trip_ids


# ============================================================
# Validate generated files
# ============================================================

def validate_dataset(df, X, y, trip_ids):
    expected_rows = N_TRIPS * (
        int(TRIP_SECONDS / DT) + 1
    )

    windows_per_trip = (
        int(TRIP_SECONDS / DT) + 1 - WINDOW_SIZE + 1
    )

    expected_windows = N_TRIPS * windows_per_trip

    assert len(df) == expected_rows
    assert X.shape == (
        expected_windows, WINDOW_SIZE, 3
    )
    assert len(y) == len(trip_ids) == expected_windows

    assert np.isfinite(X).all()
    assert set(np.unique(y)).issubset({0, 1})

    print("\nDataset validation passed.")
    print(f"Expected raw rows: {expected_rows:,}")
    print(f"Expected windows: {expected_windows:,}")

    print("\nRaw row label distribution:")
    print(df["label"].value_counts().sort_index())

    print("\nWindow label distribution:")
    print(
        pd.Series(y)
        .value_counts()
        .sort_index()
        .rename(index={0: "Normal", 1: "Rash"})
    )


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_dataset()

    X, y, trip_ids = create_windows(df)

    validate_dataset(df, X, y, trip_ids)
