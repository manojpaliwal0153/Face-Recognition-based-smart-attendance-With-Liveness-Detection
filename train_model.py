import cv2
import os
import numpy as np
import json

dataset_path = "dataset"
trainer_path = "trainer"

os.makedirs(trainer_path, exist_ok=True)

faces = []
labels = []
label_names = {}

current_id = 0

if not os.path.exists(dataset_path):
    print("Dataset folder not found!")
    exit()

for person_name in sorted(os.listdir(dataset_path)):

    person_folder = os.path.join(
        dataset_path, person_name
    )

    if not os.path.isdir(person_folder):
        continue

    label_names[current_id] = person_name

    for image_name in os.listdir(person_folder):

        image_path = os.path.join(
            person_folder, image_name
        )

        image = cv2.imread(
            image_path, cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            continue

        image = cv2.resize(image, (200, 200))

        faces.append(image)
        labels.append(current_id)

    current_id += 1

if len(faces) == 0:
    print("No face images found!")
    exit()

faces = np.array(faces)
labels = np.array(labels, dtype=np.int32)

recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.train(faces, labels)

recognizer.save(
    os.path.join(trainer_path, "face_model.yml")
)

with open(
    os.path.join(trainer_path, "names.json"), "w"
) as file:

    json.dump(label_names, file)

print("Model trained successfully!")
print("Total students:", len(label_names))
print("Total images:", len(faces))
