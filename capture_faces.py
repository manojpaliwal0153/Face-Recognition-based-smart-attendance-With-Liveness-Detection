import cv2
import os
import time

name = input("Enter student name: ").strip()

if not name:
    print("Name cannot be empty!")
    exit()

folder = os.path.join("dataset", name)
os.makedirs(folder, exist_ok=True)

video = cv2.VideoCapture(0)

if not video.isOpened():
    print("Camera not found!")
    exit()

facedetect = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

count = 0
total_images = 20
last_capture = 0
capture_interval = 0.5
start_time = time.time()
delay = 5

print("Get ready! Capturing starts in 5 seconds.")

while True:

    ret, frame = video.read()

    if not ret:
        print("Unable to read camera!")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = facedetect.detectMultiScale(
        gray, 1.3, 5
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(
            frame, (x, y),
            (x+w, y+h), (0, 255, 0), 2
        )

    elapsed = time.time() - start_time

    if elapsed < delay:

        remaining = int(delay - elapsed) + 1

        message = f"Starting in: {remaining}"

    else:

        if len(faces) == 1 and count < total_images:

            current_time = time.time()

            if current_time - last_capture >= capture_interval:

                x, y, w, h = faces[0]

                face = gray[y:y+h, x:x+w]
                face = cv2.resize(face, (200, 200))

                count += 1

                image_path = os.path.join(
                    folder, f"{count}.jpg"
                )

                cv2.imwrite(image_path, face)

                last_capture = current_time

        if len(faces) == 0:
            message = "No face detected"

        elif len(faces) > 1:
            message = "Only one person should be present"

        else:
            message = f"Images: {count}/{total_images}"

    cv2.putText(
        frame, message, (20, 40),
        cv2.FONT_HERSHEY_COMPLEX,
        0.7, (0, 255, 0), 2
    )

    cv2.imshow("Student Face Registration", frame)

    if count >= total_images:
        print("Images captured successfully!")
        cv2.waitKey(2000)
        break

    if cv2.waitKey(1) == 27:
        print("Registration cancelled!")
        break

video.release()
cv2.destroyAllWindows()
