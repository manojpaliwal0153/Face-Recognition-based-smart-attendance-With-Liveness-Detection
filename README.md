# Face Recognition Based Smart Attendance System with Liveness Detection

## 📌 Project Overview

The **Face Recognition Based Smart Attendance System with Liveness Detection** is a Python-based application designed to automate the attendance marking process using facial recognition technology.

The system captures a person's face through a webcam, identifies registered individuals, and automatically records their attendance with the current date and time.

To improve security and prevent fake attendance, the system also incorporates **Liveness Detection using Blink Detection**, which verifies that the detected face belongs to a real, live person rather than a static photograph.

## ✨ Features

- **Face Detection:** Detects human faces using computer vision techniques.
- **Face Recognition:** Identifies registered individuals from the stored face dataset.
- **Liveness Detection:** Uses eye-blink detection to verify the presence of a live person.
- **Automatic Attendance:** Marks attendance automatically after successful verification.
- **Duplicate Prevention:** Prevents multiple attendance entries for the same person on the same day.
- **CSV Attendance Records:** Stores attendance details in CSV files.
- **Real-Time Webcam Processing:** Performs face detection and recognition through a live camera feed.
- **User Registration:** Allows new users to register their faces in the dataset.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Computer Vision:** OpenCV
- **Numerical Processing:** NumPy
- **Face Recognition:** LBPH (Local Binary Patterns Histograms)
- **Liveness Detection:** Eye Blink Detection
- **Data Storage:** CSV and JSON
- **Development Environment:** Visual Studio Code

## ⚙️ How It Works

1. **Face Registration:** Captures and stores face samples of registered users.
2. **Face Detection:** Detects faces in the live webcam feed.
3. **Face Recognition:** Compares the detected face with the trained face dataset.
4. **Liveness Verification:** Checks eye blinking to ensure that a real person is present.
5. **Identity Verification:** Identifies the registered person after successful recognition.
6. **Attendance Marking:** Records the person's name, date, and time in a CSV file.



## 📊 Attendance Records

The system automatically generates CSV attendance files containing:

- Student/Employee Name
- Attendance Date
- Attendance Time

## 🔐 Security and Reliability

The integration of face recognition and blink-based liveness detection provides an additional layer of security by reducing the possibility of attendance fraud using static photographs.

## 🔮 Future Improvements

- Integration with a MySQL database.
- Web-based attendance dashboard.
- Email notifications for attendance updates.
- Advanced anti-spoofing techniques.
- Cloud-based attendance management.
- Multi-camera support.

👨‍💻 Author
Manoj Paliwal

GitHub: https://github.com/manojpaliwal0153

⭐ If you find this project useful, don't forget to give it a star!
