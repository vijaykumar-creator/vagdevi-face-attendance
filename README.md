# Vagdevi Face Attendance System

A local, browser-based face-recognition attendance application prepared for **Vagdevi Degree College, Hanamkonda**.

## Features
- Modern dashboard with student and today's attendance summaries
- Student registration with webcam face samples
- OpenCV Haar face detection + LBPH face recognition
- Live camera attendance marking (one attendance record per student per day)
- Attendance date filter and CSV export
- Student list, attendance history, and student deletion
- Local SQLite database; no cloud account required

## Requirements
- Windows 10/11
- Python 3.10 or 3.11 (64-bit recommended)
- Webcam
- Internet connection for the first-time package installation

## Run on Windows
1. Extract the ZIP file.
2. Install Python 3.10 or 3.11 from python.org. During installation, enable **Add Python to PATH**.
3. Double-click `run.bat`.
4. Wait for packages to install and the server to start.
5. Open `http://127.0.0.1:5000` in Chrome or Edge.
6. Allow camera access when prompted.

## First-time setup
1. Open **Students → Register Student**.
2. Enter a unique roll number and the student's name.
3. Keep the face centred, well-lit, and unobstructed.
4. Capture at least 3 samples (5–8 samples from slightly different angles is recommended).
5. Submit registration. The recognition model trains automatically.
6. Open **Live Attendance**, allow camera access, and click **Start Recognition**.

## Important notes
- This is a college project/demo starter, not a production-grade biometric identity system.
- Recognition accuracy depends on lighting, camera quality, pose, and sample quality. Test with your own class before using it.
- LBPH confidence is a distance score; the default acceptance threshold is 65. Lower values are stricter. Adjust the threshold in the live attendance screen if needed.
- Obtain informed consent before collecting or processing students' face data. Restrict access to the computer and back up the `data` folder securely.
- Face samples, model files, and attendance records stay on this computer in `data/` and `models/`.
- Use `http://127.0.0.1:5000` (not a public IP) for the webcam. Browser camera access is permitted on localhost.
- Do not delete `data/` or `models/` while using the application.
- If the app reports that `cv2.face` is missing, uninstall `opencv-python` and reinstall the included `opencv-contrib-python` package in the same virtual environment:
  `pip uninstall opencv-python opencv-contrib-python -y`
  `pip install -r requirements.txt`

## Troubleshooting
- **Camera not opening:** close other camera apps, refresh the page, and allow camera permission in the browser.
- **No face detected:** improve front lighting, move closer, remove obstructions, and keep one face in frame.
- **Wrong student recognized:** add more samples for each student and retrain; lower the confidence threshold.
- **Port 5000 busy:** close the other application using port 5000, then rerun `run.bat`.

## Project structure
```
Vagdevi_Face_Attendance/
├── app.py
├── requirements.txt
├── run.bat
├── README.md
├── templates/
├── static/
├── data/faces/
└── models/
```
