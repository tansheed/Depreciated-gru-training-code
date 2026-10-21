
import numpy as np
import tensorflow as tf
import joblib
from contextlib import redirect_stdout

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# 1. Load the prepared dataset
data = np.load("synthetic_driving_data_augmented.npz")

X = data["X"].astype(np.float32)
y = data["y"].astype(np.int32)
trip_ids = data["trip_ids"]

print("Dataset shape:", X.shape)
print("Labels:", np.bincount(y))

# 2. Split by complete driving sessions, not individual windows
unique_trips = np.unique(trip_ids)

train_trips, temp_trips = train_test_split(
    unique_trips,
    test_size=0.30,
    random_state=42
)

val_trips, test_trips = train_test_split(
    temp_trips,
    test_size=0.50,
    random_state=42
)

train_mask = np.isin(trip_ids, train_trips)
val_mask = np.isin(trip_ids, val_trips)
test_mask = np.isin(trip_ids, test_trips)

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]

print("\nTraining trips:", len(train_trips))
print("Validation trips:", len(val_trips))
print("Testing trips:", len(test_trips))

print("\nWindow counts:")
print("Train:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))

# 3. Normalize using training data only
scaler = StandardScaler()

scaler.fit(X_train.reshape(-1, 2))

def scale_windows(data):
    shape = data.shape
    scaled = scaler.transform(data.reshape(-1, 2))
    return scaled.reshape(shape).astype(np.float32)

X_train = scale_windows(X_train)
X_val = scale_windows(X_val)
X_test = scale_windows(X_test)

# Save scaler for future inference
joblib.dump(scaler, "rash_scaler.joblib")

# 4. Build the LSTM classifier
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(40, 2)),
    tf.keras.layers.LSTM(32),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

model.summary()

# 5. Train
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)
with open("rash_model_output.txt", "w", encoding="utf-8") as f:
    with redirect_stdout(f):

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=20,
            batch_size=64,
            callbacks=[early_stopping],
            verbose=1
        )

        # 6. Evaluate on unseen driving sessions
        print("\nTest set evaluation:")
        model.evaluate(X_test, y_test, verbose=1)
        Threshold = 0.2
        probabilities = model.predict(X_test, verbose=0).ravel()
        predictions = (probabilities >= Threshold).astype(int)

        print("\nClassification report:")
        print("At Threshold",Threshold)
        print(classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Rash"],
            zero_division=0
        ))


        print("Confusion matrix:")
        print(confusion_matrix(y_test, predictions, labels=[0, 1]))

        if len(np.unique(y_test)) == 2:
            print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))

        # 7. Save the trained model
        model.save("models/rash_lstm.keras")

        print("\nSaved model: rash_lstm.keras")
        print("Saved scaler: rash_scaler.joblib")
