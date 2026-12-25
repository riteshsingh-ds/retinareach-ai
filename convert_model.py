
import numpy as np
import tensorflow as tf
from pathlib import Path

SOURCE = Path("efficientnet_b0_dr.keras")
OUTPUT = Path("efficientnet_b0_dr.h5")

print("TensorFlow:", tf.__version__)

# 1. Load the model that already works locally
model = tf.keras.models.load_model(
    SOURCE,
    compile=False
)

print("Original model loaded.")
print("Input:", model.input_shape)
print("Output:", model.output_shape)

# 2. Save as legacy HDF5 full-model format
model.save(
    OUTPUT,
    include_optimizer=False,
    save_format="h5"
)

print("Converted model saved:", OUTPUT)

# 3. Reload converted model to verify it
converted = tf.keras.models.load_model(
    OUTPUT,
    compile=False
)

print("Converted model reloaded successfully.")

# 4. Compare predictions before and after conversion
dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)

original_prediction = model.predict(dummy, verbose=0)
converted_prediction = converted.predict(dummy, verbose=0)

difference = np.max(
    np.abs(original_prediction - converted_prediction)
)

print("Maximum prediction difference:", difference)

if not np.allclose(
    original_prediction,
    converted_prediction,
    rtol=1e-5,
    atol=1e-6
):
    raise RuntimeError("Conversion verification failed!")

print("SUCCESS: Converted model passed verification.")
