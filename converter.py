import pandas as pd
import numpy as np

# Load CSV into a DataFrame
df = pd.read_csv('synthetic_driving_data_augmented.csv')

# Convert to NumPy array and save
np.savez('synthetic_driving_data_augmented.npz', df.values)   