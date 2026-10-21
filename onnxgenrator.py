
import tensorflow as tf
import tf2onnx
import onnx
import numpy as np
import onnxruntime as ort

MODEL_FILE = "NewModels/gru_heading.keras"
ONNX_FILE = "NewModels/gru_heading.onnx"

# Load the trained model
model = tf.keras.models.load_model(MODEL_FILE)

# Read the real input dimensions
timesteps = model.input_shape[1]  # Expected: 40
features = model.input_shape[2]   # Expected: 3

print("Input shape:", model.input_shape)

# Define the input signature
input_signature = [
    tf.TensorSpec(
        shape=[None, timesteps, features],
        dtype=tf.float32,
        name="input"
    )
]

# Wrap the Keras model in a TensorFlow function
@tf.function(input_signature=input_signature)
def serving_fn(x):
    output = model(x, training=False)
    return {"probability": output}

# Convert the wrapped function to ONNX
onnx_model, _ = tf2onnx.convert.from_function(
    serving_fn,
    input_signature=input_signature,
    opset=15
)

# Save and validate
onnx.save(onnx_model, ONNX_FILE)
onnx.checker.check_model(ONNX_FILE)

print("ONNX conversion successful:", ONNX_FILE)

# Test inference
session = ort.InferenceSession(ONNX_FILE)

dummy_input = np.zeros(
    (1, timesteps, features),
    dtype=np.float32
)

input_name = session.get_inputs()[0].name
prediction = session.run(None, {input_name: dummy_input})

print("ONNX test output:", prediction[0])
print("ONNX input:", session.get_inputs()[0].shape)
print("ONNX output:", session.get_outputs()[0].name)
