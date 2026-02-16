# alertness_mediapipe.py
# Requires: pip install opencv-python mediapipe numpy

import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque

# -----------------------
# Parameters (tune if needed)
# -----------------------
EAR_THRESH = 0.20            # eye aspect ratio threshold for closed eye
WINDOW_SECONDS = 30          # time window for PERCLOS
FPS_EST_DEFAULT = 20         # if camera FPS not available
PERCLOS_SLEEP = 0.8
PERCLOS_DROWSY = 0.4
YAWN_MAR_THRESH = 0.55       # mouth aspect ratio threshold for yawn (height/width)
YAWN_COOLDOWN = 3.0          # seconds between counted yawns
SMILE_WIDTH_RATIO = 0.45     # mouth width / face width threshold to consider "smile"

# -----------------------
# Helpers
# -----------------------
mp_face_mesh = mp.solutions.face_mesh

# Eye indices (MediaPipe refined mesh)
LEFT_EYE = [33, 160, 158, 133, 153, 144]   # p1..p6 ordering for EAR
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Retrieve lip indices from MediaPipe FACEMESH_LIPS (pairs) -> unique set
LIPS_PAIRS = mp_face_mesh.FACEMESH_LIPS
LIPS_IDX = sorted({idx for pair in LIPS_PAIRS for idx in pair})

def euclid(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def eye_aspect_ratio(landmarks, eye_indices, image_w, image_h):
    pts = [(int(landmarks[idx].x * image_w), int(landmarks[idx].y * image_h)) for idx in eye_indices]
    # points: p1..p6
    A = euclid(pts[1], pts[5])
    B = euclid(pts[2], pts[4])
    C = euclid(pts[0], pts[3])
    if C == 0:
        return 0.0
    ear = (A + B) / (2.0 * C)
    return ear

def mouth_bbox_and_mar(landmarks, lip_indices, image_w, image_h):
    pts = [(int(landmarks[idx].x * image_w), int(landmarks[idx].y * image_h)) for idx in lip_indices]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    width = maxx - minx
    height = maxy - miny
    mar = (height / width) if width > 0 else 0.0
    center = ((minx + maxx) // 2, (miny + maxy) // 2)
    return (minx, miny, maxx, maxy), mar, width, height, center

# -----------------------
# Setup
# -----------------------
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False,
                                 max_num_faces=1,
                                 refine_landmarks=True,
                                 min_detection_confidence=0.5,
                                 min_tracking_confidence=0.5)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    raise SystemExit

# attempt to get camera FPS (fallback if 0)
fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0 or fps is None:
    fps = FPS_EST_DEFAULT

closed_history = deque()   # timestamps when eyes detected closed (approx)
yawn_count = 0
last_yawn_time = 0
energy = 100.0
last_frame_time = time.time()

# STOP trackbar setup
stop_flag = False
def on_stop(x):
    global stop_flag
    stop_flag = (x == 1)

cv2.namedWindow("Alertness Monitor", cv2.WINDOW_NORMAL)
cv2.createTrackbar("STOP", "Alertness Monitor", 0, 1, on_stop)

print("Starting camera. Slide STOP to 1 or press 'q' to quit.")

# -----------------------
# Main loop
# -----------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    now = time.time()
    # compute approximate FPS from frame interval for smoothing
    dt = now - last_frame_time if last_frame_time else 0.05
    last_frame_time = now

    results = face_mesh.process(rgb)
    sleep_status = "AWAKE"
    mood = "NEUTRAL"
    yawning = False
    smile = False

    if results.multi_face_landmarks:
        lm = results.multi_face_landmarks[0].landmark

        # EAR
        left_ear = eye_aspect_ratio(lm, LEFT_EYE, w, h)
        right_ear = eye_aspect_ratio(lm, RIGHT_EYE, w, h)
        ear = (left_ear + right_ear) / 2.0

        # mark closed
        if ear < EAR_THRESH:
            closed_history.append(now)

        # remove old timestamps outside window
        while closed_history and (now - closed_history[0] > WINDOW_SECONDS):
            closed_history.popleft()

        # PERCLOS (fraction of time eyes closed in last WINDOW_SECONDS)
        perclos = len(closed_history) / max(1, int(WINDOW_SECONDS * max(1, fps)))
        # classify
        if perclos >= PERCLOS_SLEEP:
            sleep_status = "SLEEPING"
        elif perclos >= PERCLOS_DROWSY:
            sleep_status = "DROWSY"
        else:
            sleep_status = "AWAKE"

        # Mouth bounding box & MAR (using lip indices)
        bbox, mar, mouth_w, mouth_h, mouth_center = mouth_bbox_and_mar(lm, LIPS_IDX, w, h)

        # face width estimate (distance between left-most & right-most face landmarks)
        # Use landmark 234 (left cheek) and 454 (right cheek) if available, otherwise approximate with bbox of full face landmarks
        xs_all = [int(pt.x * w) for pt in lm]
        face_width = max(xs_all) - min(xs_all) if xs_all else w

        # Yawn detection: big vertical mouth opening ratio and cooldown
        if mar > YAWN_MAR_THRESH and (now - last_yawn_time) > YAWN_COOLDOWN:
            yawning = True
            yawn_count += 1
            last_yawn_time = now

        # Smile detection: wide mouth relative to face width and not too tall (not yawning)
        mouth_width_ratio = mouth_w / face_width if face_width > 0 else 0
        if mouth_width_ratio > SMILE_WIDTH_RATIO and mar < 0.35:
            smile = True
            mood = "HAPPY"
        else:
            if sleep_status == "DROWSY" or yawning:
                mood = "TIRED"
            else:
                mood = "NEUTRAL"

        # draw mouth bbox
        x1, y1, x2, y2 = bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 100, 50), 1)
        cv2.putText(frame, f"MAR:{mar:.2f}", (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,100,50), 1)

        # annotate EAR
        cv2.putText(frame, f"EAR:{ear:.2f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    else:
        # no face found -> slowly reduce energy
        perclos = 0
        ear = 0

    # Energy calculation
    # Decrease energy for sleep/drowsy/tired/yawning, slight recovery otherwise
    if sleep_status == "SLEEPING":
        energy -= 0.6 * (dt * 10)
    elif sleep_status == "DROWSY":
        energy -= 0.3 * (dt * 10)
    else:
        energy += 0.2 * (dt * 10)

    if mood == "TIRED":
        energy -= 0.4 * (dt * 10)
    if yawning:
        energy -= 3

    energy = max(0.0, min(100.0, energy))

    # readiness status
    if energy > 70:
        readiness = "READY - FULL ENERGY"
        color = (0,255,0)
    elif energy > 40:
        readiness = "LOW ENERGY - CAUTION"
        color = (0,165,255)
    else:
        readiness = "VERY LOW ENERGY - REST NEEDED"
        color = (0,0,255)

    # overlay info
    cv2.putText(frame, f"Sleep:{sleep_status}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, f"Mood:{mood}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, f"Yawns:{yawn_count}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
    cv2.putText(frame, f"Energy:{int(energy)}%", (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, readiness, (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # energy bar
    bar_x, bar_y, bar_w, bar_h = 10, 220, 300, 20
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x+bar_w, bar_y+bar_h), (100,100,100), 2)
    filled = int(bar_w * (energy/100.0))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x+filled, bar_y+bar_h), color, -1)

    cv2.imshow("Alertness Monitor", frame)

    # stop conditions: STOP trackbar or 'q'
    if stop_flag or (cv2.waitKey(1) & 0xFF) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Program terminated safely.")
ss