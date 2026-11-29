
import numpy as np


data = np.load("synthetic_lstm_windows.npz")

X = data["X"]
y = data["y"]
trip_ids = data["trip_ids"]

print("Input shape:", X.shape)
print("Labels shape:", y.shape)
print("Trip IDs shape:", trip_ids.shape)

print("\nLabel counts:")
print("Normal (0):", np.sum(y == 0))
print("Rash (1):", np.sum(y == 1))

print("\nFirst window:")
print(X[0])

print("\nFirst window label:", y[0])
print("First window trip:", trip_ids[0])
