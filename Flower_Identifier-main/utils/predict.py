import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

def predict_flower(model_path, img_path):
    model = tf.keras.models.load_model(model_path)
    img = image.load_img(img_path, target_size=(180, 180))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_names = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']
    result = class_names[np.argmax(prediction)]
    confidence = np.max(prediction)
    return result, confidence
