from pathlib import Path
import cv2

out_dir = Path(__file__).resolve().parent / "tags"
out_dir.mkdir(exist_ok=True)

dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)

for tag_id in range(4):
    marker = cv2.aruco.generateImageMarker(dictionary, tag_id, 400)
    bordered = cv2.copyMakeBorder(marker, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite(str(out_dir / f"tag_{tag_id}.png"), bordered)

print("Saved tags to:", out_dir)