import base64
import binascii
import json
from pathlib import Path

import cv2
import joblib
import numpy as np

from wavelet import w2d

__class_name_to_number = {}
__class_number_to_name = {}
__model = None

SERVER_DIR = Path(__file__).resolve().parent
MODEL_PATH = SERVER_DIR.parent / "model" / "saved_model.pkl"
CLASS_DICTIONARY_PATH = SERVER_DIR / "artifacts" / "class_dictionary.json"


def classify_image(image_data, file_path=None):
    if __model is None:
        raise RuntimeError("The classifier model has not been loaded.")

    imgs = get_cropped_image_if_2_eyes(file_path, image_data)
    result = []
    for img in imgs:
        scalled_raw_img = cv2.resize(img, (32, 32))
        img_har = w2d(img, 'db1', 5)
        scalled_img_har = cv2.resize(img_har, (32, 32))
        combined_img = np.vstack((scalled_raw_img.reshape(32 * 32 * 3, 1), scalled_img_har.reshape(32 * 32, 1)))
        final = combined_img.reshape(1, 32 * 32 * 4).astype(float)
        result.append({
            'class': class_number_to_name(__model.predict(final)[0]),
            'class_probability': np.around(__model.predict_proba(final) * 100, 2).tolist()[0],
            'class_dictionary': __class_name_to_number
        })
    return result


def class_number_to_name(class_num):
    return __class_number_to_name[class_num]


def model_is_loaded():
    return __model is not None


def load_saved_artifacts():
    print("loading saved artifacts...start")
    global __class_name_to_number
    global __class_number_to_name
    global __model

    with CLASS_DICTIONARY_PATH.open("r", encoding="utf-8") as f:
        __class_name_to_number = json.load(f)
        __class_number_to_name = {v: k for k, v in __class_name_to_number.items()}

    if __model is None:
        with MODEL_PATH.open("rb") as f:
            __model = joblib.load(f)
    print("loading saved artifacts...done")


def get_cv2_image_from_base64_string(b64str):
    encoded_data = b64str.split(",", 1)[-1]
    try:
        image_bytes = base64.b64decode(encoded_data, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("The image_data field must contain a valid base64 image.") from exc
    return get_cv2_image_from_bytes(image_bytes)


def get_cv2_image_from_bytes(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("The provided data is not a valid image.")
    return img


def get_cropped_image_if_2_eyes(image_path, image_data):
    if image_path:
        img = cv2.imread(str(image_path))
    elif isinstance(image_data, bytes):
        img = get_cv2_image_from_bytes(image_data)
    else:
        img = get_cv2_image_from_base64_string(image_data)

    if img is None:
        raise ValueError("The provided image could not be read.")

    cascade_dir = Path(cv2.data.haarcascades)
    face_cascade = cv2.CascadeClassifier(str(cascade_dir / "haarcascade_frontalface_default.xml"))
    eye_cascade = cv2.CascadeClassifier(str(cascade_dir / "haarcascade_eye.xml"))
    if face_cascade.empty() or eye_cascade.empty():
        raise RuntimeError("OpenCV's face and eye detection cascades could not be loaded.")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    cropped_faces = []
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y + h, x:x + w]
        roi_color = img[y:y + h, x:x + w]
        eyes = eye_cascade.detectMultiScale(roi_gray)
        if len(eyes) >= 2:
            cropped_faces.append(roi_color)
    return cropped_faces


def get_b64_test_image_for_virat():
    with (SERVER_DIR / "b64.txt").open() as f:
        return f.read()


if __name__ == '__main__':
    load_saved_artifacts()
    print(classify_image(get_b64_test_image_for_virat()))
