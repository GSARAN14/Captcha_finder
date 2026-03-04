


import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import load_model
from pathlib import Path
from keras.saving import register_keras_serializable

"""
## Define custom layer for loading the model
"""
@register_keras_serializable()
class CTCLayer(tf.keras.layers.Layer):
    def __init__(self, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.loss_fn = tf.keras.backend.ctc_batch_cost

    def call(self, y_true, y_pred):
        batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
        input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
        label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")
        input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
        label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")
        loss = self.loss_fn(y_true, y_pred, input_length, label_length)
        self.add_loss(loss)
        return y_pred

"""
## Define constants
"""
img_width = 200
img_height = 50
max_length = 5  # Adjust this based on your dataset

# Characters present in the dataset must be as same as the one used in training
characters = sorted(list('0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'))

# Mapping characters to integers
char_to_num = layers.StringLookup(vocabulary=list(characters), mask_token=None)

# Mapping integers back to original characters
num_to_char = layers.StringLookup(
    vocabulary=char_to_num.get_vocabulary(), mask_token=None, invert=True)

"""
## Load the model
"""
script_dir = Path(__file__).parent

# Define custom objects for loading the model
custom_objects = {'CTCLayer': CTCLayer}

# Load the model with custom objects
try:
    model = load_model(script_dir / 'captcha_ocr_model.keras', 
                      custom_objects=custom_objects, 
                      compile=False)
    print("[OK] Model loaded successfully")
except Exception as e:
    print(f"[ERROR] Error loading model: {e}")
    print(f"Make sure 'captcha_ocr_model.keras' exists in {script_dir}")
    exit()

# Extract the prediction model
image_input = model.inputs[0]  # Get the image input
dense2_output = model.get_layer(name="dense2").output
prediction_model = tf.keras.models.Model(inputs=image_input, outputs=dense2_output)

"""
## Preprocessing functions
"""
# Define a function to preprocess the image
def preprocess_image(img_path):
    # Read image
    img = tf.io.read_file(img_path)
    # Decode and convert to grayscale
    img = tf.io.decode_png(img, channels=1)
    # Convert to float32 in [0, 1] range
    img = tf.image.convert_image_dtype(img, tf.float32)
    # Resize to the desired size
    img = tf.image.resize(img, [img_height, img_width])
    # Transpose the image because we want the time dimension to correspond to the width of the image.
    img = tf.transpose(img, perm=[1, 0, 2])
    # Expand dims to add batch size
    img = tf.expand_dims(img, axis=0)
    return img

# Define a function to decode the prediction
def decode_prediction(pred):
    input_len = np.ones(pred.shape[0]) * pred.shape[1]
    results = tf.keras.backend.ctc_decode(
        pred, input_length=input_len, greedy=True)[0][0][:, :max_length]
    output_text = []
    for res in results:
        res = tf.strings.reduce_join(num_to_char(res)).numpy().decode("utf-8")
        output_text.append(res)
    return output_text

"""
## Inference - Single Image Prediction
"""

# Path to the image you want to predict
image_path = 'test.png'

print("=" * 60)
print("CAPTCHA OCR - Single Image Prediction")
print("=" * 60)

# Check if model file exists
model_path = Path(__file__).parent / 'captcha_ocr_model.keras'
if not model_path.exists():
    print(f"\n❌ Error: Model file not found!")
    print(f"   Expected location: {model_path}")
    print(f"\n⚠️  Please run 'python ocr_captcha.py' first to train and save the model")
    exit()

# Check if image exists
if not Path(image_path).exists():
    print(f"\n❌ Error: Image file '{image_path}' not found!")
    print(f"   Please place your image in: {Path(__file__).parent / image_path}")
else:
    try:
        print(f"\n📷 Loading image: {image_path}")
        
        # Preprocess the image
        img = preprocess_image(image_path)
        print("[OK] Image preprocessed successfully")
        
        # Make prediction using the fine-tuned model
        print("🤖 Running prediction...")
        pred = prediction_model.predict(img, verbose=0)
        pred_text = decode_prediction(pred)
        predicted_captcha = pred_text[0]
        
        # Display results
        print("\n" + "=" * 60)
        print("📊 PREDICTION RESULTS")
        print("=" * 60)
        print(f"[OK] Predicted CAPTCHA: {predicted_captcha}")
        print("=" * 60 + "\n")
        
        # Visualize
        img_array = img[0, :, :, 0].numpy()
        plt.figure(figsize=(10, 4))
        plt.imshow(img_array.T, cmap='gray')
        plt.title(f"CAPTCHA Prediction: {predicted_captcha}", fontsize=16, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"\n[ERROR] Error during prediction: {e}")
        print("\n⚠️ Make sure:")
        print("  • The model file 'captcha_ocr_model.keras' exists in this directory")
        print("  • The image file is a valid PNG file")
        print("  • You have run 'python ocr_captcha.py' to train and save the model first")
