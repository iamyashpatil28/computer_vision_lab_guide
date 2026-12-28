import time
import cv2

from hand_tracker import detect_hands
from tag_tracker import get_tag_detections

start_time = time.monotonic()
last_ts = -1

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, raw_frame = cap.read()
    if not ret:
        break

    ts_ms = int((time.monotonic() - start_time) * 1000)
    if ts_ms <= last_ts:
        ts_ms = last_ts + 1
    last_ts = ts_ms

    # 1. Detect AprilTags on the unflipped frame
    tag_detections = get_tag_detections(raw_frame)

    # 2. Flip once for mirror-like UI and hand tracking
    frame = cv2.flip(raw_frame, 1)
    h, w = frame.shape[:2]

    frame = detect_hands(frame, ts_ms)

    # 3. Mirror tag corners into display space, then draw box + normal text
    for tid, label, pts in tag_detections:
        mirrored_pts = pts.copy()
        mirrored_pts[:, 0] = (w - 1) - mirrored_pts[:, 0]
        pts_i = mirrored_pts.astype(int)

        cv2.polylines(frame, [pts_i], True, (0, 255, 0), 2)
        x0, y0 = pts_i[0]
        cv2.putText(
            frame,
            f"{label} ({tid})",
            (int(x0), max(20, int(y0) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
        )

    cv2.imshow("img", frame)
    if (cv2.waitKey(1) & 0xFF) == 27:
        break

cap.release()
cv2.destroyAllWindows()