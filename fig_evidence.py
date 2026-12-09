"""Evidence figure: 2 annotated crops at the two test-document snapshot moments."""
import cv2
import numpy as np
from pathlib import Path

video_path = Path.cwd() / "final" / "staff_annotated.mp4"
cap = cv2.VideoCapture(str(video_path))

def grab(f):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    assert ok
    return fr

PICKS = [
    (430, (455, 490, 210, 235), "t=17.2s  frame 428-430 - bent over, light shirt; matches the test document's snapshot 2"),
    (860, (450, 55, 215, 245), "t=34.4s  frame 860 - walking, dark jacket; matches the test document's snapshot 1 (tag box)"),
]
tiles = []
for f, (x, y, w, h), label in PICKS:
    fr = grab(f)
    c = fr[y:y + h, x:x + w]
    sc = 340 / c.shape[1]
    c = cv2.resize(c, (340, int(c.shape[0] * sc)), interpolation=cv2.INTER_CUBIC)
    bar = np.zeros((40, 340, 3), np.uint8)
    cv2.putText(bar, label, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                (255, 255, 255), 2, cv2.LINE_AA)
    tiles.append(np.vstack([bar, c]))

hmax = max(t.shape[0] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
sheet = np.hstack(tiles)

fig_path = Path.cwd() / "work" / "fig_evidence.jpg"

cv2.imwrite(str(fig_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 93])
print("saved fig_evidence.jpg", sheet.shape)