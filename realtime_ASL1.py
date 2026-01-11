import cv2
import numpy as np
import time
from collections import deque
import mediapipe as mp
from tensorflow.keras.models import load_model

# =============================
# KONFIGURASI
# =============================
IMAGE_SIZE = 48
MODEL_PATH = "model_ASL.h5"

SMOOTHING_FRAMES = 12
HOLD_TIME = 0.6

CLASS_NAMES = [
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z','del','nothing','space'
]

# =============================
# WARNA UI
# =============================
COLOR_BG      = (26, 26, 28)
COLOR_PANEL   = (32, 32, 36)
COLOR_TEXT    = (180, 180, 185)
COLOR_ACCENT  = (180, 120, 150)
COLOR_BOX     = (150, 120, 140)
COLOR_BAR_BG  = (70, 70, 75)

# =============================
# LOAD MODEL
# =============================
model = load_model(MODEL_PATH, compile=False)
print("[INFO] Model ASL dimuat")

# =============================
# MEDIAPIPE
# =============================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# =============================
# UTIL FUNCTION
# =============================
def adjust_gamma(image, gamma=1.0):
    invGamma = 1.0 / gamma
    table = np.array([
        ((i / 255.0) ** invGamma) * 255
        for i in np.arange(256)
    ]).astype("uint8")
    return cv2.LUT(image, table)

# =============================
# BUFFER & STATE
# =============================
prediction_buffer = deque(maxlen=SMOOTHING_FRAMES)
stable_label = "-"
stable_conf = 0.0
last_change_time = time.time()

# =============================
# WEBCAM
# =============================
cap = cv2.VideoCapture(0)
cap.set(3, 960)
cap.set(4, 720)

# =============================
# GUI WINDOW & SLIDER
# =============================
cv2.namedWindow("ASL Detection")

cv2.createTrackbar("Brightness", "ASL Detection", 50, 100, lambda x: None)
cv2.createTrackbar("Contrast", "ASL Detection", 50, 100, lambda x: None)

# =============================
# MAIN LOOP
# =============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    panel_width = 360
    gui = np.zeros((h, w + panel_width, 3), dtype=np.uint8)
    gui[:] = COLOR_BG
    gui[:, :w] = frame
    gui[:, w:] = COLOR_PANEL

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    detected = False
    roi_rgb = np.zeros((150,150,3), dtype=np.uint8)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            x_list, y_list = [], []

            for lm in hand_landmarks.landmark:
                x_list.append(int(lm.x * w))
                y_list.append(int(lm.y * h))

            x1 = max(min(x_list) - 20, 0)
            y1 = max(min(y_list) - 20, 0)
            x2 = min(max(x_list) + 20, w)
            y2 = min(max(y_list) + 20, h)

            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            # =============================
            # === MANUAL BRIGHTNESS / CONTRAST ===
            # =============================
            brightness = cv2.getTrackbarPos("Brightness", "ASL Detection") - 50
            contrast   = cv2.getTrackbarPos("Contrast", "ASL Detection") / 50
            roi = cv2.convertScaleAbs(roi, alpha=contrast, beta=brightness)

            # =============================
            # === GRAYSCALE + CLAHE ===
            # =============================
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            roi_gray = clahe.apply(roi_gray)

            # =============================
            # === AUTO GAMMA (ADAPTIF CAHAYA) ===
            # =============================
            mean_light = np.mean(roi_gray)

            if mean_light < 80:
                roi_gray = adjust_gamma(roi_gray, gamma=0.6)
            elif mean_light > 180:
                roi_gray = adjust_gamma(roi_gray, gamma=1.5)

            # =============================
            # === MODEL INPUT ===
            # =============================
            roi_gray = cv2.resize(roi_gray, (IMAGE_SIZE, IMAGE_SIZE))
            roi_gray = roi_gray / 255.0
            roi_input = roi_gray.reshape(1, IMAGE_SIZE, IMAGE_SIZE, 1)

            preds = model.predict(roi_input, verbose=0)[0]
            class_id = np.argmax(preds)
            confidence = preds[class_id]

            prediction_buffer.append(CLASS_NAMES[class_id])
            detected = True

            roi_rgb = cv2.resize(roi, (150,150))
            cv2.rectangle(gui, (x1,y1), (x2,y2), COLOR_BOX, 2)

    # =============================
    # SMOOTHING
    # =============================
    if detected and len(prediction_buffer) > 0:
        voted_label = max(set(prediction_buffer),
                          key=prediction_buffer.count)

        now = time.time()
        if voted_label != stable_label:
            if now - last_change_time >= HOLD_TIME:
                stable_label = voted_label
                stable_conf = confidence
                last_change_time = now
        else:
            last_change_time = now

    # =============================
    # PANEL KANAN
    # =============================
    px = w + 24

    cv2.putText(gui, "ASL Realtime Detection",
                (px, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                COLOR_ACCENT, 2)

    cv2.putText(gui, "Detected Sign",
                (px, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                COLOR_TEXT, 2)

    cv2.putText(gui, stable_label,
                (px, 155),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                COLOR_ACCENT, 3)

    cv2.putText(gui, f"Confidence {stable_conf*100:.1f}%",
                (px, 210),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                COLOR_TEXT, 2)

    bar_w, bar_h = 280, 18
    bar_y = 230

    cv2.rectangle(gui, (px, bar_y),
                  (px + bar_w, bar_y + bar_h),
                  COLOR_BAR_BG, -1)

    cv2.rectangle(gui, (px, bar_y),
                  (px + int(bar_w * stable_conf), bar_y + bar_h),
                  COLOR_ACCENT, -1)

    # =============================
    # ROI PREVIEW
    # =============================
    gui[300:450, px:px+150] = roi_rgb
    cv2.rectangle(gui, (px,300), (px+150,450),
                  COLOR_ACCENT, 1)

    cv2.putText(gui, "ROI Input",
                (px, 470),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                COLOR_ACCENT, 1)

    cv2.putText(gui, "Press Q to Exit",
                (px + 160, 470),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                COLOR_TEXT, 1)

    cv2.imshow("ASL Detection", gui)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:  # Q atau ESC
        break

cap.release()
cv2.destroyAllWindows()