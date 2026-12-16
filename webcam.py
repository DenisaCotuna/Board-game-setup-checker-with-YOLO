import cv2
from ultralytics import YOLO

model = YOLO("runs/detect/runs/all-components/experiment-2/weights/best.pt")
print("Model classes:", model.names)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Could not connect to DroidCam!")
    exit()
ROTATIONS = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]
rot = 1
print("DroidCam connected! YOLO is running. Keys: r = rotate, s = save, q = quit")
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to receive frame")
        break
    if ROTATIONS[rot] is not None:
        frame = cv2.rotate(frame, ROTATIONS[rot])
    results = model.predict(
        source=frame,
        conf=0.5,
        imgsz=640,
        verbose=False
    )
    annotated_frame = results[0].plot()
    cv2.imshow("Munchkin YOLO - DroidCam", annotated_frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        rot = (rot + 1) % len(ROTATIONS)
        print("Rotation:", ["0°", "90° clockwise", "180°", "90° counter-clockwise"][rot])
    elif key == ord('s'):
        cv2.imwrite("munchkin_capture.jpg", frame)
        print("Image saved!")

cap.release()
cv2.destroyAllWindows()