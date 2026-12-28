import cv2
import mediapipe as mp
from mediapipe.tasks import python
import numpy as np
from pathlib import Path
import time

start_time = time.monotonic()
last_ts = -1

MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"

base_options = python.BaseOptions(model_asset_path = str(MODEL_PATH))
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options= base_options,
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    min_hand_detection_confidence=0.4,
    min_tracking_confidence=0.4,
    num_hands = 2
    )
detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

mp_drawing = mp.tasks.vision.drawing_utils
mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing_styles = mp.tasks.vision.drawing_styles
default_conn_spec = {pair: mp.tasks.vision.drawing_utils.DrawingSpec() for pair in HAND_CONNECTIONS}

def draw_landmarks(img,detection_results):
    img_copy = np.copy(img)

    for hand_landmarks in detection_results.hand_landmarks:
        mp_drawing.draw_landmarks(
            img_copy,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            default_conn_spec
        )

    return img_copy


def detect_hands(image,ts_ms):
    rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB,data = rgb)

    detection_result = detector.detect_for_video(img, ts_ms)
    drawn_image = draw_landmarks(img.numpy_view(),detection_result)

    return cv2.cvtColor(drawn_image,cv2.COLOR_RGB2BGR)

'''
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read() #ret(bool) tells if we received the data from read function
    if ret:
        ts_ms = int((time.monotonic() - start_time) * 1000)
        if ts_ms <= last_ts:
            ts_ms = last_ts + 1
        last_ts = ts_ms

        frame = cv2.flip(frame, 1)
        frame = detect_hands(frame,ts_ms)
        cv2.imshow('img',frame) #shows image on screen

        key = cv2.waitKey(1) #1 mean wait for 1 ms after every frame
        if key ==  27: #27 means esc
            break
    else:
        break
cap.release()
cv2.destroyAllWindows()
'''