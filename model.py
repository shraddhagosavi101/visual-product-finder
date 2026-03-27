import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image

# ✅ Model for feature extraction
feature_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')

# ✅ Model for classification
classification_model = MobileNetV2(weights='imagenet')  # include_top=True


# 🔹 Feature extraction function
def extract_features(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    features = feature_model.predict(img_array)
    return features.flatten()


# 🔹 Classification function
def classify_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    preds = classification_model.predict(img_array)

    decoded = decode_predictions(preds, top=1)[0][0]

    label = decoded[1]
    confidence = decoded[2]

    return label, confidence