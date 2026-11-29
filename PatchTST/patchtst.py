
import time
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

from tensorflow import keras
from tensorflow.keras import layers

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
DATA_PATH = "synthetic_driving_data_augmented.npz" # The Input Dataset file

MODEL_PATH = "rash_patchtst.keras"
SCALER_PATH = "patchtst_scaler.joblib"
PREDICTIONS_PATH = "patchtst_predictions.csv"

PATCH_LENGTH = 8
PATCH_STRIDE = 4
D_MODEL = 64
NUM_HEADS = 4
FF_DIM = 128
DROPOUT = 0.15
BATCH_SIZE = 128
EPOCHS = 40
LEARNING_RATE = 0.001

np.random.seed(SEED)
tf.random.set_seed(SEED)

# ============================================================
# 1. LOAD DATA
# ============================================================

data = np.load(DATA_PATH, allow_pickle=True)

X = data["X"].astype(np.float32)
y = data["y"].astype(np.int32).reshape(-1)
trip_ids = data["trip_ids"]

print("\nDataset loaded")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Unique trips:", len(np.unique(trip_ids)))
print("Class distribution:", np.unique(y, return_counts=True))

if X.ndim != 3:
    raise ValueError("Expected X with shape (samples, timesteps, features)")

if len(X) != len(y) or len(y) != len(trip_ids):
    raise ValueError("X, y and trip_ids must have equal sample counts.")

if not np.isin(y, [0, 1]).all():
    raise ValueError("Labels must be 0=Normal and 1=Rash.")

if X.shape[1] < PATCH_LENGTH:
    raise ValueError("Sequence is shorter than PATCH_LENGTH.")

# ============================================================
# 2. SPLIT BY TRIP, NOT BY WINDOW
# ============================================================

# First: 70% of trips for training, 30% temporary.
split1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=SEED,
)

train_idx, temp_idx = next(
    split1.split(X, y, groups=trip_ids)
)

# Second: split remaining trips equally into validation and test.
split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=SEED,
)

val_rel, test_rel = next(
    split2.split(
        X[temp_idx],
        y[temp_idx],
        groups=trip_ids[temp_idx],
    )
)

val_idx = temp_idx[val_rel]
test_idx = temp_idx[test_rel]

print("\nSplit sizes")
print("Train:", len(train_idx))
print("Validation:", len(val_idx))
print("Test:", len(test_idx))

train_trips = set(trip_ids[train_idx].tolist())
val_trips = set(trip_ids[val_idx].tolist())
test_trips = set(trip_ids[test_idx].tolist())

assert train_trips.isdisjoint(val_trips)
assert train_trips.isdisjoint(test_trips)
assert val_trips.isdisjoint(test_trips)

print("Trip leakage check: PASSED")

X_train, X_val, X_test = (
    X[train_idx].copy(),
    X[val_idx].copy(),
    X[test_idx].copy(),
)

y_train, y_val, y_test = (
    y[train_idx],
    y[val_idx],
    y[test_idx],
)

# ============================================================
# 3. SCALE FEATURES
# ============================================================

# Fit the scaler ONLY on training data.
n_features = X.shape[2]

scaler = StandardScaler()
scaler.fit(X_train.reshape(-1, n_features))

def scale_windows(data):
    original_shape = data.shape
    scaled = scaler.transform(
        data.reshape(-1, n_features)
    )
    return scaled.reshape(original_shape).astype(np.float32)

X_train = scale_windows(X_train)
X_val = scale_windows(X_val)
X_test = scale_windows(X_test)

joblib.dump(scaler, SCALER_PATH)
print("Scaler saved:", SCALER_PATH)

# ============================================================
# 4. PATCHTST-STYLE MODEL
# ============================================================

def transformer_encoder(x, name):
    # Self-attention
    residual = x

    x = layers.LayerNormalization(
        epsilon=1e-6,
        name=f"{name}_norm1",
    )(x)

    attention = layers.MultiHeadAttention(
        num_heads=NUM_HEADS,
        key_dim=D_MODEL // NUM_HEADS,
        dropout=DROPOUT,
        name=f"{name}_attention",
    )(x, x)

    x = layers.Add(name=f"{name}_residual1")(
        [residual, attention]
    )

    # Feed-forward network
    residual = x

    x = layers.LayerNormalization(
        epsilon=1e-6,
        name=f"{name}_norm2",
    )(x)

    x = layers.Dense(
        FF_DIM,
        activation="gelu",
        name=f"{name}_ff1",
    )(x)

    x = layers.Dropout(
        DROPOUT,
        name=f"{name}_dropout",
    )(x)

    x = layers.Dense(
        D_MODEL,
        name=f"{name}_ff2",
    )(x)

    x = layers.Add(name=f"{name}_residual2")(
        [residual, x]
    )

    return x


def build_patchtst(input_shape):
    timesteps, features = input_shape

    # Each Conv1D output represents one temporal patch.
    num_patches = (
        (timesteps - PATCH_LENGTH) // PATCH_STRIDE
    ) + 1

    inputs = keras.Input(
        shape=input_shape,
        name="vehicle_sensor_window",
    )

    # Patch embedding: (40, 2) -> (9, 64)
    x = layers.Conv1D(
        filters=D_MODEL,
        kernel_size=PATCH_LENGTH,
        strides=PATCH_STRIDE,
        padding="valid",
        name="patch_embedding",
    )(inputs)

    # Learnable temporal position embeddings.
    positions = tf.range(num_patches)

    position_embedding = layers.Embedding(
        input_dim=num_patches,
        output_dim=D_MODEL,
        name="position_embedding",
    )(positions)

    x = layers.Add(name="add_position")(
        [x, position_embedding]
    )

    x = layers.Dropout(DROPOUT)(x)

    # Transformer encoder blocks.
    x = transformer_encoder(x, "encoder1")
    x = transformer_encoder(x, "encoder2")

    # Binary classification head.
    x = layers.LayerNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(
        32,
        activation="relu",
        name="classifier_dense",
    )(x)

    x = layers.Dropout(DROPOUT)(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="rash_probability",
    )(x)

    model = keras.Model(
        inputs,
        outputs,
        name="PatchTST_Rash_Detector",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )

    return model


model = build_patchtst(X_train.shape[1:])

model.summary()

# ============================================================
# 5. TRAIN
# ============================================================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train,
)

class_weights = {
    int(c): float(w)
    for c, w in zip(classes, weights)
}

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=7,
        restore_best_weights=True,
        verbose=1,
    ),
    keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1,
    ),
]

print("\nTraining PatchTST...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1,
)

# Reload the best saved model.
model = keras.models.load_model(MODEL_PATH)

print("\nBest model loaded:", MODEL_PATH)

# ============================================================
# 6. EVALUATE ON UNSEEN TRIPS
# ============================================================

probabilities = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=0,
).reshape(-1)

# Default threshold. Tune using validation data if necessary.
predictions = (probabilities >= 0.5).astype(np.int32)

print("\n========== TEST RESULTS ==========")

print("Accuracy :", accuracy_score(y_test, predictions))
print(
    "Precision:",
    precision_score(y_test, predictions, zero_division=0),
)
print(
    "Recall   :",
    recall_score(y_test, predictions, zero_division=0),
)
print(
    "F1-score :",
    f1_score(y_test, predictions, zero_division=0),
)

if len(np.unique(y_test)) == 2:
    print("ROC-AUC  :", roc_auc_score(y_test, probabilities))
else:
    print("ROC-AUC unavailable: test set contains one class.")

print("\nClassification report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Normal", "Rash"],
        zero_division=0,
    )
)

print("Confusion matrix:")
print(
    confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )
)

# ============================================================
# 7. SAVE TEST PREDICTIONS
# ============================================================

results = pd.DataFrame({
    "trip_id": trip_ids[test_idx],
    "actual_label": y_test,
    "rash_probability": probabilities,
    "predicted_label": predictions,
})

results.to_csv(PREDICTIONS_PATH, index=False)

print("\nPredictions saved:", PREDICTIONS_PATH)

# ============================================================
# 8. MEASURE INFERENCE LATENCY
# ============================================================

# Warm-up first.
sample = X_test[:1]
model.predict(sample, verbose=0)

repeats = min(100, len(X_test))
start = time.perf_counter()

for i in range(repeats):
    model.predict(X_test[i:i+1], verbose=0)

elapsed = time.perf_counter() - start
latency_ms = (elapsed / repeats) * 1000

print(f"\nSingle-window inference: {latency_ms:.2f} ms")
print("Model saved:", MODEL_PATH)
print("Scaler saved:", SCALER_PATH)
print("\nTraining and evaluation complete.")
