import sys
import cv2

path = sys.argv[1] if len(sys.argv) > 1 else "board_topdown.jpeg"
image = cv2.imread(path)
if image is None:
    raise RuntimeError(f"Could not open {path}")
print("Image shape:", image.shape)
SCALE = 0.7
points = []
def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        px, py = int(round(x / SCALE)), int(round(y / SCALE))
        points.append([px, py])
        print(f"Point {len(points)}: [{px}, {py}]")
    elif event == cv2.EVENT_RBUTTONDOWN and points:
        print("Removed", points.pop())
cv2.namedWindow("Pick points")
cv2.setMouseCallback("Pick points", on_click)
base = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
while True:
    display = base.copy()
    for i, (px, py) in enumerate(points, 1):
        c = (int(px * SCALE), int(py * SCALE))
        cv2.circle(display, c, 5, (0, 255, 0), -1)
        cv2.putText(display, str(i), (c[0] + 8, c[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imshow("Pick points", display)
    if cv2.waitKey(20) & 0xFF == ord("q"):
        break
cv2.destroyAllWindows()
print("All points:", points)