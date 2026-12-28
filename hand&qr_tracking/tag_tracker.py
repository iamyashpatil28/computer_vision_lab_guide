import cv2
import numpy as np

TAG_MAP = {
    0: "NaCl",
    1: "HCl",
}

_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
_detector = cv2.aruco.ArucoDetector(_dict, cv2.aruco.DetectorParameters())


def get_tag_detections(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners_list, ids, _ = _detector.detectMarkers(gray)
    detections = []

    if ids is None:
        return detections

    for corners, raw_id in zip(corners_list, ids.flatten()):
        tid = int(raw_id)
        label = TAG_MAP.get(tid, f"TAG_{tid}")
        pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
        detections.append((tid, label, pts))

    return detections


def detect_tags(image):
    out = np.copy(image)
    for _, label, pts in get_tag_detections(image):
        pts_i = np.round(pts).astype(int)
        cv2.polylines(out, [pts_i], True, (0, 255, 0), 2)
        cv2.putText(
            out,
            label,
            (int(pts_i[0][0]), max(20, int(pts_i[0][1]) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
        )
    return out