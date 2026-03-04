import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import load_model
from pathlib import Path
import os
from keras.saving import register_keras_serializable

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

img_width = 200
img_height = 50
max_length = 5

characters = sorted(list('0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'))
char_to_num = layers.StringLookup(vocabulary=list(characters), mask_token=None)
num_to_char = layers.StringLookup(
    vocabulary=char_to_num.get_vocabulary(), mask_token=None, invert=True)

script_dir = Path(__file__).parent

try:
    model = load_model(script_dir / 'captcha_ocr_model.keras', 
                      custom_objects={'CTCLayer': CTCLayer}, 
                      compile=False)
    print("[OK] Model loaded successfully")
except Exception as e:
    print(f"[ERROR] Error loading model: {e}")
    exit()

image_input = model.inputs[0]
dense2_output = model.get_layer(name="dense2").output
prediction_model = tf.keras.models.Model(inputs=image_input, outputs=dense2_output)

def preprocess_image(img_path):
    img = tf.io.read_file(img_path)
    img = tf.io.decode_png(img, channels=1)
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = tf.image.resize(img, [img_height, img_width])
    img = tf.transpose(img, perm=[1, 0, 2])
    img = tf.expand_dims(img, axis=0)
    return img

def decode_prediction(pred):
    input_len = np.ones(pred.shape[0]) * pred.shape[1]
    results = tf.keras.backend.ctc_decode(
        pred, input_length=input_len, greedy=True)[0][0][:, :max_length]
    output_text = []
    for res in results:
        res = tf.strings.reduce_join(num_to_char(res)).numpy().decode("utf-8")
        output_text.append(res)
    return output_text

data_dir = script_dir / "captcha_dataset1"
images = sorted(list(map(str, list(data_dir.glob("*.png")))))[:20]  # First 20 images

print("\n" + "=" * 80)
print("VALIDATION TEST - First 20 Images from Dataset")
print("=" * 80)

correct = 0
total = len(images)

for idx, img_path in enumerate(images):
    filename = os.path.basename(img_path)
    actual_label = filename.split(".png")[0].split("_")[0]
    
    try:
        img = preprocess_image(img_path)
        pred = prediction_model.predict(img, verbose=0)
        pred_text = decode_prediction(pred)
        predicted_captcha = pred_text[0]
        
        match = "OK" if predicted_captcha == actual_label else "FAIL"
        if predicted_captcha == actual_label:
            correct += 1
        
        print(f"[{match}] Actual: {actual_label:5s} | Predicted: {predicted_captcha:5s} | File: {filename}")
    except Exception as e:
        print(f"[ERROR] {filename}: {e}")

accuracy = (correct / total) * 100 if total > 0 else 0
print("\n" + "=" * 80)
print(f"Accuracy: {correct}/{total} = {accuracy:.1f}%")
print("=" * 80 + "\n")
