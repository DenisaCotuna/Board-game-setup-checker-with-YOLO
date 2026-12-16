import os
import json
import time
import threading
import tkinter as tk
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO


SAVE_DIR = "captures"
DEFAULT_SOURCE = "0"
MIN_PLAYERS, MAX_PLAYERS = 3, 6
PREVIEW_MAX_W = 640
PREVIEW_MAX_H = 560
ROTATIONS = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]
ROTATION_NAMES = ["0°", "90° clockwise", "180°", "90° counter-clockwise"]
DEFAULT_ROTATION = 1

MODEL_PATH = "runs/detect/runs/all-components/experiment-4/weights/best.pt"
CONF = 0.5
TREASURE_CLASSES = {"Treasure deck"}
DOOR_CLASSES = {"Door cards stack"}
DOOR_CARD_CLASSES = {"Door card"}
TREASURE_CARD_CLASSES = {"Treasure card"}
CARDS_PER_TYPE = 4
PLAYER_MARKER_CLASSES = {"Player markers"}

BOARD_REGIONS = {
    "treasure_deck":         np.array([[400, 562], [580, 562], [580, 651], [400, 651]], dtype=np.int32),
    "treasure_discard_area": np.array([[398, 687], [577, 687], [577, 778], [398, 778]], dtype=np.int32),
    "door_deck":             np.array([[76, 809],  [254, 809], [254, 902], [76, 902]],  dtype=np.int32),
    "door_discard_area":     np.array([[74, 935],  [253, 935], [253, 1031], [74, 1031]], dtype=np.int32),
    "starting_area":         np.array([[335, 945], [559, 945], [559, 1020], [335, 1020]], dtype=np.int32),
}

COLOR_RANGES = {
    "red":    [(0, 8), (170, 179)],
    "orange": [(9, 20)],
    "yellow": [(21, 35)],
    "green":  [(36, 85)],
    "blue":   [(86, 130)],
    "purple": [(131, 169)],
}
START_COLORS = []
MIN_SAT, MIN_VAL = 70, 60
DICT_NAME = cv2.aruco.DICT_4X4_50
VALID_IDS = {0, 1, 2, 3}
SCALE = 2
MAX_ERR_PX = 30
MARKER_CM = 6.0
DX_CM = 21.0
DY_CM = 49.0
MARGIN_CM = 3.0
PX_PER_CM = 20
S = MARKER_CM * PX_PER_CM
WIDTH = int(round((DX_CM + MARKER_CM + 2 * MARGIN_CM) * PX_PER_CM))
HEIGHT = int(round((DY_CM + MARKER_CM + 2 * MARGIN_CM) * PX_PER_CM))
_x_left = (MARGIN_CM + MARKER_CM / 2) * PX_PER_CM
_x_right = _x_left + DX_CM * PX_PER_CM
_y_bottom = _x_left + DY_CM * PX_PER_CM
CX = {0: _x_left, 1: _x_right, 2: _x_right, 3: _x_left}
CY = {0: _x_left, 1: _x_left, 2: _y_bottom, 3: _y_bottom}


def dst_corners(i):
    h = S / 2
    return np.array([[CX[i] - h, CY[i] - h], [CX[i] + h, CY[i] - h],
                     [CX[i] + h, CY[i] + h], [CX[i] - h, CY[i] + h]], dtype=np.float32)

_p = cv2.aruco.DetectorParameters()
_p.adaptiveThreshWinSizeMin = 3
_p.adaptiveThreshWinSizeMax = 63
_p.adaptiveThreshWinSizeStep = 4
_p.polygonalApproxAccuracyRate = 0.04
_p.errorCorrectionRate = 0.6
_p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
DETECTOR = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT_NAME), _p)
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_model = None
def get_model():
    global _model
    if _model is None:
        _model = YOLO(MODEL_PATH)
        print("Model classes:", _model.names)
    return _model

def detect_markers(image):
    gray0 = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variants = [
        (CLAHE.apply(gray0), 2),
        (gray0, 2),
        (gray0, 1),
        (cv2.GaussianBlur(gray0, (5, 5), 0), 3),
    ]
    found = {}
    for gray, scale in variants:
        if scale != 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        corners, ids, _ = DETECTOR.detectMarkers(gray)
        if ids is None:
            continue
        for c, i in zip(corners, ids.flatten()):
            i = int(i)
            if i in VALID_IDS and i not in found:
                found[i] = c.reshape(4, 2) / scale
        if len(found) == len(VALID_IDS):
            break
    return found

def detect_objects(img):
    model = get_model()
    result = model.predict(img, conf=CONF, verbose=False)[0]
    out = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        name = model.names[int(box.cls[0])]
        out.append((name, float(box.conf[0]), ((x1 + x2) / 2, (y1 + y2) / 2), (x1, y1, x2, y2)))
    return out

START_PAD = 30
START_UPSCALE = 4
START_CONF = 0.35
START_IMGSZ = 1280

def detect_player_markers_start(warped):
    x, y, w, h = cv2.boundingRect(BOARD_REGIONS["starting_area"])
    x0, y0 = max(0, x - START_PAD), max(0, y - START_PAD)
    x1 = min(warped.shape[1], x + w + START_PAD)
    y1 = min(warped.shape[0], y + h + START_PAD)
    crop = warped[y0:y1, x0:x1]
    big = cv2.resize(crop, None, fx=START_UPSCALE, fy=START_UPSCALE,
                     interpolation=cv2.INTER_CUBIC)

    model = get_model()
    result = model.predict(big, conf=START_CONF, imgsz=START_IMGSZ, verbose=False)[0]
    out = []
    for box in result.boxes:
        name = model.names[int(box.cls[0])]
        if name not in PLAYER_MARKER_CLASSES:
            continue
        bx1, by1, bx2, by2 = [v / START_UPSCALE for v in box.xyxy[0].tolist()]
        bx1, bx2, by1, by2 = bx1 + x0, bx2 + x0, by1 + y0, by2 + y0
        out.append((name, float(box.conf[0]),
                    ((bx1 + bx2) / 2, (by1 + by2) / 2), (bx1, by1, bx2, by2)))
    return out

def in_region(point, poly):
    return cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), False) >= 0

OVERLAP_MIN = 0.3
def box_overlap(box, poly):
    x1, y1, x2, y2 = box
    area = max(1.0, (x2 - x1) * (y2 - y1))
    rect = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    inter, _ = cv2.intersectConvexConvex(rect, poly.astype(np.float32))
    return inter / area

def classify_color(crop):
    h, w = crop.shape[:2]
    crop = crop[int(h * 0.05):int(h * 0.75), int(w * 0.10):int(w * 0.90)]
    if crop.size == 0:
        return None, None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = (hsv[..., 1] >= MIN_SAT) & (hsv[..., 2] >= MIN_VAL)
    if mask.sum() < 0.1 * mask.size:
        return None, None
    shifted = (hsv[..., 0][mask].astype(int) + 10) % 180
    hist = np.bincount(shifted, minlength=180)
    hist = np.convolve(hist, np.ones(9), mode="same") 
    hue = int((np.argmax(hist) - 10) % 180)
    for name, ranges in COLOR_RANGES.items():
        if any(low <= hue <= high for low, high in ranges):
            return name, hue
    return None, hue

def check_cards_on_board(warped, n_players):
    dets = detect_objects(warped)
    problems = []
    CARD_CLASSES = TREASURE_CLASSES | DOOR_CLASSES
    ANY_OBJECT_CLASSES = CARD_CLASSES | PLAYER_MARKER_CLASSES | TREASURE_CARD_CLASSES | DOOR_CARD_CLASSES
    def inside(region, classes):
        return [d for d in dets
                if d[0] in classes and box_overlap(d[3], BOARD_REGIONS[region]) >= OVERLAP_MIN]

    t = inside("treasure_deck", CARD_CLASSES)
    if any(d[0] in DOOR_CLASSES for d in t):
        problems.append("a door card is on the treasure deck area")
    elif not any(d[0] in TREASURE_CLASSES for d in t):
        problems.append("no treasure deck on the treasure deck area")
    d = inside("door_deck", CARD_CLASSES)
    if any(x[0] in TREASURE_CLASSES for x in d):
        problems.append("a treasure card is on the door deck area")
    elif not any(x[0] in DOOR_CLASSES for x in d):
        problems.append("no door deck on the door deck area")

    if inside("treasure_discard_area", ANY_OBJECT_CLASSES):
        problems.append("the treasure discard area is not empty")
    if inside("door_discard_area", ANY_OBJECT_CLASSES):
        problems.append("the door discard area is not empty")

    start_dets = detect_player_markers_start(warped)
    markers = [d for d in dets if d[0] in PLAYER_MARKER_CLASSES] + start_dets
    on_start = [x for x in markers
                if box_overlap(x[3], BOARD_REGIONS["starting_area"]) >= OVERLAP_MIN]
    if len(on_start) == 0:
        problems.append("no player markers found on the starting area")

    vis = warped.copy()
    for name, poly in BOARD_REGIONS.items():
        cv2.polylines(vis, [poly], True, (0, 0, 255), 2)
    for name, conf, _, (x1, y1, x2, y2) in dets + start_dets:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(vis, f"{name} {conf:.2f}", (int(x1), int(y1) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    if problems:
        return False, "Setup is incorrect: " + "; ".join(problems) + ".", vis
    return True, f"Board OK: decks in place, discard areas empty, {n_players} player markers.", vis


def validate_board(frame, n_players):
    markers = detect_markers(frame)
    if len(markers) < 3:
        missing = sorted(VALID_IDS - set(markers))
        os.makedirs(SAVE_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(SAVE_DIR, "board_last_failed_frame.jpg"), frame)
        return False, f"Setup is incorrect: marker(s) {missing} not found. "\
                      "Make sure at least 3 markers are fully visible and in focus.", None

    ids = sorted(markers)
    src = np.concatenate([markers[i] for i in ids]).astype(np.float32)
    dst = np.concatenate([dst_corners(i) for i in ids]).astype(np.float32)
    matrix, _ = cv2.findHomography(src, dst, 0)
    if matrix is None:
        return False, "Setup is incorrect: could not compute the board transformation.", None

    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    err = np.linalg.norm(proj - dst, axis=1).reshape(len(ids), 4).mean(axis=1)
    if err.max() > MAX_ERR_PX:
        return False, "Setup is incorrect: the markers are not where they should be "\
                      f"(error {err.max():.0f} px). Check that nothing moved.", None

    warped = cv2.warpPerspective(frame, matrix, (WIDTH, HEIGHT))
    ok, msg, vis = check_cards_on_board(warped, n_players)
    if not ok:
        os.makedirs(SAVE_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(SAVE_DIR, "board_last_failed_check.jpg"), vis)
        return False, msg, None
    return True, msg, warped

def validate_start_area(frame, n_players):
    model = get_model()
    result = model.predict(frame, conf=0.25, imgsz=1280, verbose=False)[0]
    dets = []
    for box in result.boxes:
        name = model.names[int(box.cls[0])]
        if name not in PLAYER_MARKER_CLASSES:
            continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        color, hue = classify_color(frame[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)])
        dets.append((float(box.conf[0]), (x1, y1, x2, y2), color, hue))

    vis = frame.copy()
    for conf, (x1, y1, x2, y2), color, hue in dets:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(vis, f"{color or '?'} h{hue} {conf:.2f}", (int(x1), int(y1) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    os.makedirs(SAVE_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(SAVE_DIR, "start_area_last_check.jpg"), vis)

    if len(dets) != n_players:
        confs = ", ".join(f"{d[0]:.2f}" for d in dets) or "none"
        return False, (f"Setup is incorrect: expected {n_players} player markers on the "
                       f"starting area, found {len(dets)} (confidences: {confs}). "
                       "See captures/start_area_last_check.jpg.")

    unknown = [d[3] for d in dets if d[2] is None]
    if unknown:
        return False, ("Setup is incorrect: could not recognize the color of "
                       f"{len(unknown)} marker(s) (measured hues: {unknown}). "
                       "Try better lighting or adjust COLOR_RANGES.")

    colors = [d[2] for d in dets]
    if len(set(colors)) != len(colors):
        return False, ("Setup is incorrect: two markers have the same color "
                       f"({', '.join(sorted(colors))}).")

    START_COLORS[:] = sorted(colors)
    return True, (f"{n_players} player markers found on the starting area: "
                  f"{', '.join(START_COLORS)}.")


def validate_player(frame, player_number, taken_colors):
    dets = detect_objects(frame)
    markers = [d for d in dets if d[0] in PLAYER_MARKER_CLASSES]
    door_cards = [d for d in dets if d[0] in DOOR_CARD_CLASSES]
    treasure_cards = [d for d in dets if d[0] in TREASURE_CARD_CLASSES]
    vis = frame.copy()
    for name, conf, _, (x1, y1, x2, y2) in dets:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(vis, f"{name} {conf:.2f}", (int(x1), int(y1) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    os.makedirs(SAVE_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(SAVE_DIR, "player_last_check.jpg"), vis)
    problems = []
    if len(door_cards) != CARDS_PER_TYPE:
        problems.append(f"expected {CARDS_PER_TYPE} door cards, found {len(door_cards)}")
    if len(treasure_cards) != CARDS_PER_TYPE:
        problems.append(f"expected {CARDS_PER_TYPE} treasure cards, found {len(treasure_cards)}")
    if len(markers) != 1:
        problems.append(f"expected 1 player marker, found {len(markers)}")
    if problems:
        return False, ("Setup is incorrect: " + "; ".join(problems) +
                       ". See captures/player_last_check.jpg."), None
    x1, y1, x2, y2 = [max(0, int(v)) for v in markers[0][3]]
    color, hue = classify_color(frame[y1:y2, x1:x2])
    if color is None:
        return False, (f"Setup is incorrect: could not recognize the marker color "
                       f"(measured hue: {hue}). Try better lighting."), None
    if START_COLORS and color not in START_COLORS:
        return False, (f"Setup is incorrect: {color} was not among the markers on the "
                       f"starting area ({', '.join(START_COLORS)})."), None
    for p, c in taken_colors.items():
        if c == color and p != player_number:
            return False, f"Setup is incorrect: {color} is already used by Player {p}.", None
    return True, (f"Player {player_number}: {CARDS_PER_TYPE} door cards, "
                  f"{CARDS_PER_TYPE} treasure cards, marker color {color}."), color


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Munchkin setup")
        self.geometry("1000x780")
        self.rotation_idx = DEFAULT_ROTATION

        self.running = False
        self.connected = False
        self.connect_error = None
        self.last_frame = None
        self.photo_ref = None

        self.n_players = 0
        self.player_colors = {}
        START_COLORS.clear()
        self.items = []
        self.done_labels = []
        self.done = []
        self.selected = tk.IntVar(value=0)

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.show_start_screen()

    def show_start_screen(self):
        self.stop_camera()
        for w in self.winfo_children():
            w.destroy()

        frame = tk.Frame(self)
        frame.pack(expand=True)

        tk.Label(frame, text=f"Insert number of players (min {MIN_PLAYERS} - max {MAX_PLAYERS}):",
                 font=("Arial", 16)).pack(pady=10)

        self.players_var = tk.StringVar()
        entry = tk.Entry(frame, textvariable=self.players_var, font=("Arial", 16),
                         width=5, justify="center")
        entry.pack(pady=5)
        entry.focus()
        entry.bind("<Return>", lambda e: self.start_setup())

        tk.Button(frame, text="Start", font=("Arial", 14), command=self.start_setup).pack(pady=10)

    def start_setup(self):
        text = self.players_var.get().strip()
        if not text.isdigit() or not (MIN_PLAYERS <= int(text) <= MAX_PLAYERS):
            messagebox.showwarning("Invalid number",
                                   f"Please enter a number from {MIN_PLAYERS} to {MAX_PLAYERS}.")
            return
        n = int(text)
        self.n_players = n
        self.player_colors = {}
        self.items = ["Board", "Starting area"] + [f"Player {i} setup" for i in range(1, n + 1)]
        self.done = [False] * len(self.items)
        self.selected.set(0)
        self.show_checklist_screen()

    def show_checklist_screen(self):
        for w in self.winfo_children():
            w.destroy()

        # Left: checklist
        left = tk.Frame(self, padx=15, pady=15)
        left.pack(side="left", fill="y")
        tk.Label(left, text="Checklist", font=("Arial", 16, "bold")).pack(anchor="w", pady=(0, 10))

        self.done_labels = []
        for i, name in enumerate(self.items):
            row = tk.Frame(left)
            row.pack(anchor="w", pady=3)
            lbl = tk.Label(row, text="☐", font=("Arial", 16), width=2)
            lbl.pack(side="left")
            tk.Radiobutton(row, text=name, variable=self.selected, value=i,
                           font=("Arial", 13)).pack(side="left")
            self.done_labels.append(lbl)

        tk.Button(left, text="← Change players", command=self.show_start_screen).pack(
            anchor="w", pady=(25, 0))
        right = tk.Frame(self, padx=15, pady=15)
        right.pack(side="left", fill="both", expand=True)

        src_row = tk.Frame(right)
        src_row.pack(anchor="w", pady=(0, 8))
        tk.Label(src_row, text="Camera source:").pack(side="left")
        self.source_var = tk.StringVar(value=DEFAULT_SOURCE)
        tk.Entry(src_row, textvariable=self.source_var, width=28).pack(side="left", padx=6)
        self.connect_btn = tk.Button(src_row, text="Connect to DroidCam", command=self.connect_camera)
        self.connect_btn.pack(side="left")
        self.rotate_btn = tk.Button(src_row, text=f"Rotate ({ROTATION_NAMES[self.rotation_idx]})",
                                    command=self.rotate_camera)
        self.rotate_btn.pack(side="left", padx=(6, 0))
        self.status_var = tk.StringVar(value="Connect the camera, select an item, then take a picture.")
        tk.Label(right, textvariable=self.status_var, wraplength=600, justify="left").pack(
            side="bottom", pady=6)

        self.capture_btn = tk.Button(right, text="Take picture", font=("Arial", 14),
                                     state="disabled", command=self.take_picture)
        self.capture_btn.pack(side="bottom", pady=4)

        self.preview = tk.Label(right, text="Not connected", bg="#222", fg="white",
                                width=40, height=20)
        self.preview.pack(pady=8)
        self.update_preview()
    def connect_camera(self):
        if self.running:
            self.stop_camera()
            self.connect_btn.config(text="Connect to DroidCam")
            self.capture_btn.config(state="disabled")
            self.preview.config(image="", text="Not connected", width=40, height=20)
            self.status_var.set("Disconnected.")
            return

        src = self.source_var.get().strip()
        source = int(src) if src.isdigit() else src
        self.connect_error = None
        self.connected = False
        self.running = True
        self.connect_btn.config(text="Disconnect")
        self.status_var.set("Connecting...")
        threading.Thread(target=self.camera_loop, args=(source,), daemon=True).start()

    def camera_loop(self, source):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            self.connect_error = f"Could not open camera source: {source}"
            self.running = False
            return
        self.connected = True
        while self.running:
            ok, frame = cap.read()
            if ok:
                code = ROTATIONS[self.rotation_idx]
                if code is not None:
                    frame = cv2.rotate(frame, code)
                self.last_frame = frame
            else:
                time.sleep(0.05)
        cap.release()
        self.connected = False

    def rotate_camera(self):
        self.rotation_idx = (self.rotation_idx + 1) % len(ROTATIONS)
        self.rotate_btn.config(text=f"Rotate ({ROTATION_NAMES[self.rotation_idx]})")

    def stop_camera(self):
        self.running = False
        self.last_frame = None

    def update_preview(self):
        if not hasattr(self, "preview") or not self.preview.winfo_exists():
            return

        if self.connect_error:
            self.status_var.set(self.connect_error)
            self.connect_btn.config(text="Connect to DroidCam")
            self.capture_btn.config(state="disabled")
            self.connect_error = None

        frame = self.last_frame
        if self.connected and frame is not None:
            if str(self.capture_btn["state"]) == "disabled":
                self.capture_btn.config(state="normal")
                self.status_var.set("Connected. Select an item and take a picture.")
            h, w = frame.shape[:2]
            scale = min(PREVIEW_MAX_W / w, PREVIEW_MAX_H / h)
            small = cv2.resize(frame, (int(w * scale), int(h * scale)))
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            self.photo_ref = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.preview.config(image=self.photo_ref, text="", width=0, height=0)

        self.after(30, self.update_preview)
    def take_picture(self):
        if self.last_frame is None:
            self.status_var.set("No frame received yet.")
            return

        frame = self.last_frame.copy()
        idx = self.selected.get()
        name = self.items[idx]

        self.status_var.set("Checking setup...")
        self.update_idletasks()

        warped = None
        color = None
        player_no = idx - 1
        if idx == 0:
            ok, msg, warped = validate_board(frame, self.n_players)
        elif idx == 1:
            ok, msg = validate_start_area(frame, self.n_players)
        else:
            ok, msg, color = validate_player(frame, player_no, self.player_colors)

        if not ok:
            self.status_var.set(msg)
            messagebox.showwarning("Setup is incorrect", msg)
            return

        os.makedirs(SAVE_DIR, exist_ok=True)
        base = name.lower().replace(" ", "_")
        path = os.path.join(SAVE_DIR, base + ".jpg")
        cv2.imwrite(path, frame)
        if warped is not None:
            cv2.imwrite(os.path.join(SAVE_DIR, base + "_topdown.jpg"), warped)

        if color is not None:
            self.player_colors[player_no] = color
            with open(os.path.join(SAVE_DIR, "player_colors.json"), "w") as f:
                json.dump({f"Player {p}": c for p, c in sorted(self.player_colors.items())}, f, indent=2)

        self.done[idx] = True
        self.done_labels[idx].config(text="☑", fg="green")
        self.status_var.set(f"{msg} Saved '{name}' -> {os.path.abspath(path)}")
        for step in range(1, len(self.items) + 1):
            nxt = (idx + step) % len(self.items)
            if not self.done[nxt]:
                self.selected.set(nxt)
                break
        else:
            self.status_var.set("All pictures taken. Setup complete!")

    def on_close(self):
        self.stop_camera()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()