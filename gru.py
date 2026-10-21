
import numpy as np
import joblib
import tensorflow as tf
from contextlib import redirect_stdout

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, GRU, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping

# -------------------------------
# 1. Load the SAME dataset
# -------------------------------
data = np.load("synthetic_lstm_windows.npz")

X = data["X"].astype(np.float32)
y = data["y"].astype(np.int32)
trip_ids = data["trip_ids"]

print("Input shape:", X.shape)
print("Labels shape:", y.shape)
print("Unique trips:", len(np.unique(trip_ids)))

# -------------------------------
# 2. Split by trip ID
# -------------------------------
unique_trips = np.unique(trip_ids)

train_trips, remaining_trips = train_test_split(
    unique_trips,
    test_size=0.30,
    random_state=42
)

val_trips, test_trips = train_test_split(
    remaining_trips,
    test_size=0.50,
    random_state=42
)

train_mask = np.isin(trip_ids, train_trips)
val_mask = np.isin(trip_ids, val_trips)
test_mask = np.isin(trip_ids, test_trips)

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]

print("\nTraining windows:", len(X_train))
print("Validation windows:", len(X_val))
print("Test windows:", len(X_test))

# -------------------------------
# 3. Scale using training data only
# -------------------------------
scaler = StandardScaler()

X_train = scaler.fit_transform(
    X_train.reshape(-1, X_train.shape[-1])
).reshape(X_train.shape)

X_val = scaler.transform(
    X_val.reshape(-1, X_val.shape[-1])
).reshape(X_val.shape)

X_test = scaler.transform(
    X_test.reshape(-1, X_test.shape[-1])
).reshape(X_test.shape)

joblib.dump(scaler, "gru_scaler.joblib")

# -------------------------------
# 4. Build the GRU model
# -------------------------------
tf.keras.utils.set_random_seed(42)

model = Sequential([
    Input(shape=(40, 2)),
    GRU(32),
    Dropout(0.2),
    Dense(16, activation="relu"),
    Dense(1, activation="sigmoid")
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

# -------------------------------
# 5. Train the GRU
# -------------------------------
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=64,
    callbacks=[early_stopping],
    verbose=1
)

# -------------------------------
# 6. Evaluate on unseen trips
# -------------------------------
loss, accuracy, precision, recall = model.evaluate(
    X_test, y_test, verbose=0
)
Threshold = 0.2
probabilities = model.predict(X_test, verbose=0).ravel()
predictions = (probabilities >= Threshold).astype(int)


with open("gru_result.txt", "w", encoding="utf-8") as f:
    with redirect_stdout(f):    

 

        print("\n===== GRU TEST RESULTS =====")
        print("Dataset Extended 1")
        print("At Theshold: ",Threshold)
        print(f"Test loss:  {loss:.4f}")
        print(f"Accuracy:   {accuracy:.4f}")
        print(f"Precision:  {precision:.4f}")
        print(f"Recall:     {recall:.4f}")

        print("\nClassification report:")
        print(classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Rash"],
            digits=4,
            zero_division=0
        ))

        print("Confusion matrix:")
        print(confusion_matrix(y_test, predictions, labels=[0, 1]))

        if len(np.unique(y_test)) == 2:
            print("ROC-AUC:", round(
                roc_auc_score(y_test, probabilities), 4
            ))

# -------------------------------
# 7. Save GRU separately
# -------------------------------
model.save("models/rash_gru.keras")

print("\nSaved model: rash_gru.keras")
print("Saved scaler: gru_scaler.joblib")
