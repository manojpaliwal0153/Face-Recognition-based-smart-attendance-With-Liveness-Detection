
# ==========================================
# 1. SUPPRESS UNNECESSARY WARNINGS AND LOGS
# ==========================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"

import warnings
warnings.filterwarnings("ignore")

import logging
logging.disable(logging.CRITICAL)

import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)


# ==========================================
# 2. IMPORT LIBRARIES
# ==========================================

import cv2
import mediapipe as mp
import csv
import json
import math

from datetime import datetime


# ==========================================
# 3. LOAD FACE RECOGNITION MODEL
# ==========================================

recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.read("trainer/face_model.yml")

with open("trainer/names.json", "r") as file:
    label_names = json.load(file)


# ==========================================
# 4. INITIALIZE MEDIAPIPE
# ==========================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ==========================================
# 5. EYE LANDMARK INDICES
# ==========================================

LEFT_EYE = [362, 385, 387, 263, 373, 380]

RIGHT_EYE = [33, 160, 158, 133, 153, 144]


# ==========================================
# 6. CALCULATE EYE ASPECT RATIO
# ==========================================

def calculate_ear(eye_points):

    vertical_1 = math.dist(
        eye_points[1], eye_points[5]
    )

    vertical_2 = math.dist(
        eye_points[2], eye_points[4]
    )

    horizontal = math.dist(
        eye_points[0], eye_points[3]
    )

    if horizontal == 0:
        return 0

    ear = (
        vertical_1 + vertical_2
    ) / (2.0 * horizontal)

    return ear


# ==========================================
# 7. CREATE ATTENDANCE FILE
# ==========================================

os.makedirs("Attendance", exist_ok=True)

date = datetime.now().strftime("%Y-%m-%d")

filename = f"Attendance/Attendance_{date}.csv"

marked_names = set()

if os.path.exists(filename):

    with open(filename, "r", newline="") as file:

        reader = csv.DictReader(file)

        for row in reader:
            marked_names.add(row["Name"])

else:

    with open(filename, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(["Date", "Time", "Name"])


# ==========================================
# 8. MARK ATTENDANCE
# ==========================================

def mark_attendance(name):

    if name in marked_names:
        return False

    now = datetime.now()

    with open(filename, "a", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S"),
            name
        ])

    marked_names.add(name)

    print("Attendance marked for:", name)

    return True


# ==========================================
# 9. OPEN WEBCAM
# ==========================================

video = cv2.VideoCapture(0)

if not video.isOpened():

    face_mesh.close()
    print("Camera not found!")
    exit()


# ==========================================
# 10. LIVENESS VARIABLES
# ==========================================

EAR_THRESHOLD = 0.20
OPEN_THRESHOLD = 0.23

eyes_open_seen = False
eyes_closed = False

blink_count = 0
live_verified = False


print("Face Recognition Attendance System Started")
print("Please look at the camera and blink your eyes.")
print("Press ESC to exit.")


# ==========================================
# 11. MAIN LOOP
# ==========================================

while True:

    ret, frame = video.read()

    if not ret:
        break

    gray = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY
    )

    rgb = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    results = face_mesh.process(rgb)

    display_name = "No face detected"

    color = (0, 0, 255)

    # ======================================
    # 12. DETECT FACE
    # ======================================

    if results.multi_face_landmarks:

        face_landmarks = results.multi_face_landmarks[0]

        height, width, _ = frame.shape

        points = []

        for landmark in face_landmarks.landmark:

            px = int(landmark.x * width)
            py = int(landmark.y * height)

            points.append((px, py))

        x_values = [p[0] for p in points]
        y_values = [p[1] for p in points]

        x = max(0, min(x_values))
        y = max(0, min(y_values))

        x2 = min(width, max(x_values))
        y2 = min(height, max(y_values))

        # ==================================
        # 13. CALCULATE EAR
        # ==================================

        left_eye_points = [
            points[i] for i in LEFT_EYE
        ]

        right_eye_points = [
            points[i] for i in RIGHT_EYE
        ]

        left_ear = calculate_ear(left_eye_points)

        right_ear = calculate_ear(right_eye_points)

        ear = (left_ear + right_ear) / 2.0

        # ==================================
        # 14. BLINK DETECTION
        # ==================================

        if not live_verified:

            if ear > OPEN_THRESHOLD:

                eyes_open_seen = True

                if eyes_closed:

                    blink_count += 1
                    eyes_closed = False

                    if blink_count >= 1:
                        live_verified = True

            elif ear < EAR_THRESHOLD and eyes_open_seen:

                eyes_closed = True

            display_name = "Please blink your eyes"
            color = (0, 255, 255)

        # ==================================
        # 15. FACE RECOGNITION
        # ==================================

        if live_verified:

            face = gray[y:y2, x:x2]

            if face.size > 0:

                face = cv2.resize(face, (200, 200))

                label, confidence = recognizer.predict(face)

                if confidence < 70:

                    name = label_names.get(
                        str(label), "Unknown"
                    )

                    display_name = name
                    color = (0, 255, 0)

                    if name not in marked_names:
                        mark_attendance(name)

                    else:
                        display_name = name + " - Already Marked"

                else:

                    display_name = "Unknown Person"
                    color = (0, 0, 255)

        # ==================================
        # 16. DISPLAY FACE AND STATUS
        # ==================================

        cv2.rectangle(
            frame,
            (x, y),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            frame,
            display_name,
            (x, max(30, y - 10)),
            cv2.FONT_HERSHEY_COMPLEX,
            0.7,
            color,
            2
        )

        cv2.putText(
            frame,
            f"EAR: {ear:.2f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        if not live_verified:

            cv2.putText(
                frame,
                f"Blinks: {blink_count}/1",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

        else:

            cv2.putText(
                frame,
                "LIVENESS VERIFIED",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    else:

        # Reset when face disappears

        eyes_open_seen = False
        eyes_closed = False
        blink_count = 0
        live_verified = False

    # ======================================
    # 17. DISPLAY WEBCAM
    # ======================================

    cv2.imshow(
        "Face Recognition + Liveness Attendance",
        frame
    )

    if cv2.waitKey(1) == 27:
        break


# ==========================================
# 18. RELEASE RESOURCES
# ==========================================

video.release()

face_mesh.close()

cv2.destroyAllWindows()

print("Attendance system closed.")
