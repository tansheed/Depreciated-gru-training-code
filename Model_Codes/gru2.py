#     Uses Lane change as direction parameter as well.


import os
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# --------------------------------------------------
# 1. Reproducibility and configuration
# --------------------------------------------------
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


DATA_FILE = "/../Datasets/synthetic_lstm_windows3.npz" # The Input Dataset file

MODEL_FILE = "/../NewModels/2/gru_lane_change.keras"
SCALER_FILE = "/../NewModels/2/gru_lane_change_scaler.pkl"
RESULTS_FILE = "/../NewModels/2/gru_lane_change_results.json"
REPORT_FILE = "/../NewModels/2/gru_lane_change_result.txt"
HISTORY_FILE = "/../NewModels/2/gru_lane_change_history.csv"

EPOCHS = 40
BATCH_SIZE = 128
THRESHOLD = 0.2

FEATURES = [
    "vehicle_speed",
    "lane_change",
    "lane_change_rate",
]

# --------------------------------------------------
# 2. Load lane-change dataset
# --------------------------------------------------
data = np.load(DATA_FILE, allow_pickle=False)

X = data["X"].astype(np.float32)
y = data["y"].astype(np.int64)
groups = data["trip_ids"].astype(str)

if X.ndim != 3 or X.shape[2] != len(FEATURES):
    raise ValueError(
        f"Expected X shape (samples, timesteps, {len(FEATURES)}), "
        f"got {X.shape}. Regenerate the lane-change dataset first."
    )

if not (len(X) == len(y) == len(groups)):
    raise ValueError("X, y, and trip_ids have different lengths.")

if not np.array_equal(np.unique(y), [0, 1]):
    raise ValueError("Expected binary labels 0 and 1.")

if not np.isfinite(X).all():
    raise ValueError("X contains NaN or infinite values.")

print("X shape:", X.shape)
print("Features:", FEATURES)
print("Label counts:", dict(zip(*np.unique(y, return_counts=True))))
print("Unique trips:", len(np.unique(groups)))

# --------------------------------------------------
# 3. Split by complete trips: 60% train, 20% val, 20% test
# --------------------------------------------------
split1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=SEED,
)
trainval_idx, test_idx = next(split1.split(X, y, groups))

split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.25,
    random_state=SEED,
)
train_rel, val_rel = next(
    split2.split(
        X[trainval_idx],
        y[trainval_idx],
        groups[trainval_idx],
    )
)

train_idx = trainval_idx[train_rel]
val_idx = trainval_idx[val_rel]

X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]
X_test, y_test = X[test_idx], y[test_idx]

train_trips = set(groups[train_idx])
val_trips = set(groups[val_idx])
test_trips = set(groups[test_idx])

assert train_trips.isdisjoint(val_trips)
assert train_trips.isdisjoint(test_trips)
assert val_trips.isdisjoint(test_trips)

print("Trips — train:", len(train_trips))
print("Trips — validation:", len(val_trips))
print("Trips — test:", len(test_trips))
print("Windows — train:", len(train_idx))
print("Windows — validation:", len(val_idx))
print("Windows — test:", len(test_idx))

# --------------------------------------------------
# 4. Fit scaler on training data only
# --------------------------------------------------
n_features = X.shape[2]

scaler = StandardScaler()
scaler.fit(X_train.reshape(-1, n_features))

def scale_windows(arr):
    shape = arr.shape
    scaled = scaler.transform(arr.reshape(-1, n_features))
    return scaled.reshape(shape).astype(np.float32)

X_train = scale_windows(X_train)
X_val = scale_windows(X_val)
X_test = scale_windows(X_test)

# --------------------------------------------------
# 5. Build GRU model
# --------------------------------------------------
model = Sequential([
    Input(shape=(X.shape[1], n_features)),
    GRU(64, return_sequences=True),
    Dropout(0.25),
    GRU(32),
    Dropout(0.20),
    Dense(16, activation="relu"),
    Dense(1, activation="sigmoid"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc"),
    ],
)

model.summary()

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True,
        verbose=1,
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1,
    ),
]

# --------------------------------------------------
# 6. Train
# --------------------------------------------------
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    shuffle=True,
    verbose=1,
)

# --------------------------------------------------
# 7. Evaluate on held-out trips
# --------------------------------------------------
probabilities = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=0,
).ravel()

predictions = (probabilities >= THRESHOLD).astype(np.int64)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)

cm = confusion_matrix(y_test, predictions, labels=[0, 1])

report = classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Normal", "Rash"],
    zero_division=0,
)

roc_auc = (
    float(roc_auc_score(y_test, probabilities))
    if len(np.unique(y_test)) == 2
    else None
)

print("\nGRU LANE-CHANGE TEST RESULTS")
print("Threshold :", THRESHOLD)
print("Accuracy  :", accuracy)
print("Precision :", precision)
print("Recall    :", recall)
print("F1-score  :", f1)
print("ROC-AUC   :", roc_auc)
print("Confusion matrix:\n", cm)
print("\nClassification report:\n", report)

# --------------------------------------------------
# 8. Save evaluation metrics
# --------------------------------------------------
results = {
    "model": "GRU",
    "features": FEATURES,
    "threshold": THRESHOLD,
    "input_shape": list(X.shape[1:]),
    "train_trips": len(train_trips),
    "validation_trips": len(val_trips),
    "test_trips": len(test_trips),
    "test_windows": len(y_test),
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1": float(f1),
    "roc_auc": roc_auc,
    "confusion_matrix": cm.tolist(),
}

# --------------------------------------------------
# 9. Save model, scaler, metrics, and report
# --------------------------------------------------
os.makedirs("NewModels", exist_ok=True)

model.save(MODEL_FILE)
joblib.dump(scaler, SCALER_FILE)

with open(RESULTS_FILE, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

pd.DataFrame(history.history).to_csv(
    HISTORY_FILE,
    index=False,
)

with open(REPORT_FILE, "w", encoding="utf-8") as f:
    f.write("GRU LANE-CHANGE RASH-DRIVING RESULTS\n")
    f.write("=" * 42 + "\n\n")
    f.write(f"Features: {', '.join(FEATURES)}\n")
    f.write(f"Threshold: {THRESHOLD}\n")
    f.write(f"Train trips: {len(train_trips)}\n")
    f.write(f"Validation trips: {len(val_trips)}\n")
    f.write(f"Test trips: {len(test_trips)}\n")
    f.write(f"Test windows: {len(y_test)}\n\n")
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall: {recall:.4f}\n")
    f.write(f"F1-score: {f1:.4f}\n")
    f.write(f"ROC-AUC: {roc_auc}\n\n")
    f.write("Confusion Matrix:\n")
    f.write(np.array2string(cm))
    f.write("\n\nClassification Report:\n")
    f.write(report)

print("\nSaved model:", MODEL_FILE)
print("Saved scaler:", SCALER_FILE)
print("Saved metrics:", RESULTS_FILE)
print("Saved report:", REPORT_FILE)
print("Saved history:", HISTORY_FILE)
