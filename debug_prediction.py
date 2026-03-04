import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
from pathlib import Path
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

script_dir = Path(__file__).parent
from tensorflow.keras.models import load_model

model = load_model(script_dir / 'captcha_ocr_model.keras', 
                   custom_objects={'CTCLayer': CTCLayer}, 
                   compile=False)

img_width = 200
img_height = 50
characters = sorted(list('0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'))
char_to_num = layers.StringLookup(vocabulary=list(characters), mask_token=None)
num_to_char = layers.StringLookup(vocabulary=char_to_num.get_vocabulary(), mask_token=None, invert=True)

print("[INFO] === DEBUG TRACE ===")
print(f"Character set size: {len(characters)}")
print(f"char_to_num vocabulary size: {len(char_to_num.get_vocabulary())}")
print(f"char_to_num vocabulary: {char_to_num.get_vocabulary()}")

# Test encoding a label
test_label = "06SoN"
encoded = char_to_num(tf.constant([[*test_label]]))
decoded_back = tf.strings.reduce_join(num_to_char(encoded)).numpy().decode('utf-8')
print(f"\n[TEST] Label: {test_label}")
print(f"[TEST] Encoded: {encoded.numpy()}")
print(f"[TEST] Decoded back: {decoded_back}")

# Load and preprocess an actual image
def preprocess_image(img_path):
    img = tf.io.read_file(img_path)
    img = tf.io.decode_png(img, channels=1)
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = tf.image.resize(img, [img_height, img_width])
    img = tf.transpose(img, perm=[1, 0, 2])
    img = tf.expand_dims(img, axis=0)
    return img

# Find an image that should predict correctly (06SoN.png)
img_path = script_dir / "captcha_dataset1" / "06SoN.png"
if img_path.exists():
    img = preprocess_image(str(img_path))
    print(f"\n[INFO] Image shape: {img.shape}")
    print(f"[INFO] Image dtype: {img.dtype}")
    print(f"[INFO] Image min/max: {tf.reduce_min(img).numpy()}/{tf.reduce_max(img).numpy()}")
    
    image_input = model.inputs[0]
    dense2_output = model.get_layer(name="dense2").output
    prediction_model = tf.keras.models.Model(inputs=image_input, outputs=dense2_output)
    
    pred = prediction_model.predict(img, verbose=0)
    print(f"\n[DEBUG] Prediction shape: {pred.shape}")
    print(f"[DEBUG] Prediction dtype: {pred.dtype}")
    print(f"[DEBUG] Prediction min/max: {np.min(pred)}/{np.max(pred)}")
    print(f"[DEBUG] Prediction argmax per position: {np.argmax(pred[0], axis=1)}")
    
    max_length = 5
    input_len = np.ones(pred.shape[0]) * pred.shape[1]
    decoded = tf.keras.backend.ctc_decode(pred, input_length=input_len, greedy=True)[0][0][:, :max_length]
    print(f"[DEBUG] CTC decoded shape: {decoded.shape}")
    print(f"[DEBUG] CTC decoded: {decoded.numpy()}")
    
    result = tf.strings.reduce_join(num_to_char(decoded)).numpy().decode("utf-8")
    print(f"\n[RESULT] Predicted: {result}")
else:
    print(f"[ERROR] Image not found: {img_path}")
