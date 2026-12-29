import os
import csv
import json
import sqlite3
import base64
import shutil
import io

from datetime import datetime, date
from pathlib import Path

import cv2
import numpy as np

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    redirect,
    url_for,
    flash,
    Response
)


# =====================================================
# 1. PROJECT PATHS
# =====================================================

ROOT = Path(__file__).resolve().parent

DB_PATH = ROOT / "data" / "attendance.db"
FACE_DIR = ROOT / "data" / "faces"
MODEL_PATH = ROOT / "models" / "lbph_model.yml"
LABELS_PATH = ROOT / "models" / "labels.json"

# Create required folders automatically
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
FACE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. FLASK APPLICATION
# =====================================================

app = Flask(__name__)

app.secret_key = os.environ.get(
    "SECRET_KEY",
    "vagdevi-attendance-local-key"
)

app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024


# =====================================================
# 3. FACE DETECTOR
# =====================================================

CASCADE_PATH = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(CASCADE_PATH)


# =====================================================
# 4. DATABASE CONNECTION
# =====================================================

def db():
    con = sqlite3.connect(str(DB_PATH))
    con.row_factory = sqlite3.Row
    return con


# =====================================================
# 5. DATABASE INITIALIZATION
# =====================================================

def init_db():

    with db() as con:

        # Students table
        con.execute("""
            CREATE TABLE IF NOT EXISTS students (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                roll_no TEXT UNIQUE NOT NULL,

                name TEXT NOT NULL,

                department TEXT DEFAULT '',

                year TEXT DEFAULT '',

                created_at TEXT NOT NULL

            )
        """)

        # Attendance table
        con.execute("""
            CREATE TABLE IF NOT EXISTS attendance (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                student_id INTEGER NOT NULL,

                attended_at TEXT NOT NULL,

                attendance_date TEXT NOT NULL,

                status TEXT DEFAULT 'Present',

                FOREIGN KEY(student_id)
                REFERENCES students(id),

                UNIQUE(student_id, attendance_date)

            )
        """)

        con.commit()


# IMPORTANT:
# Initialize database when Flask/Gunicorn imports this file.
# This fixes the Render error:
# sqlite3.OperationalError: no such table: students

init_db()


# =====================================================
# 6. DECODE CAMERA IMAGE
# =====================================================

def decode_image(data_url):

    if not data_url or "," not in data_url:
        raise ValueError("No image data received.")

    raw = base64.b64decode(
        data_url.split(",", 1)[1]
    )

    arr = np.frombuffer(
        raw,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        arr,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Could not read the captured image.")

    return image


# =====================================================
# 7. EXTRACT FACE
# =====================================================

def extract_face(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(80, 80)
    )

    if len(faces) == 0:
        return None

    x, y, w, h = max(
        faces,
        key=lambda f: f[2] * f[3]
    )

    face = gray[y:y+h, x:x+w]

    return cv2.resize(
        face,
        (200, 200)
    )


# =====================================================
# 8. GET STUDENT NAME
# =====================================================

def get_student_name(student_id):

    with db() as con:

        row = con.execute(
            "SELECT name FROM students WHERE id=?",
            (student_id,)
        ).fetchone()

    return row["name"] if row else "Unknown"


# =====================================================
# 9. TRAIN FACE RECOGNITION MODEL
# =====================================================

def train_model():

    if not hasattr(cv2, "face"):

        return False, (
            "OpenCV face module is missing. "
            "Install opencv-contrib-python."
        )

    faces = []
    labels = []

    label_map = {}

    with db() as con:

        students = con.execute(
            "SELECT id, roll_no FROM students ORDER BY id"
        ).fetchall()

    for student in students:

        folder = FACE_DIR / str(student["id"])

        if not folder.exists():
            continue

        label_map[str(student["id"])] = {
            "roll_no": student["roll_no"],
            "name": get_student_name(student["id"])
        }

        for img_path in folder.glob("*.jpg"):

            img = cv2.imread(
                str(img_path),
                cv2.IMREAD_GRAYSCALE
            )

            if img is not None:

                faces.append(
                    cv2.resize(img, (200, 200))
                )

                labels.append(
                    int(student["id"])
                )

    if not faces:

        return False, (
            "Register at least one student with "
            "face samples before training."
        )

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    recognizer.train(
        faces,
        np.array(labels, dtype=np.int32)
    )

    recognizer.write(
        str(MODEL_PATH)
    )

    LABELS_PATH.write_text(
        json.dumps(label_map, indent=2),
        encoding="utf-8"
    )

    return True, (
        f"Model trained with {len(faces)} face samples."
    )


# =====================================================
# 10. MARK ATTENDANCE
# =====================================================

def mark_attendance(student_id):

    now = datetime.now()

    with db() as con:

        con.execute("""
            INSERT OR IGNORE INTO attendance

            (
                student_id,
                attended_at,
                attendance_date,
                status
            )

            VALUES (?, ?, ?, 'Present')

        """, (
            student_id,
            now.strftime("%Y-%m-%d %H:%M:%S"),
            now.strftime("%Y-%m-%d")
        ))

        con.commit()

        row = con.execute(
            "SELECT changes() AS changed"
        ).fetchone()

    return row["changed"] == 1


# =====================================================
# 11. DASHBOARD
# =====================================================

@app.route("/")
def dashboard():

    today = date.today().isoformat()

    with db() as con:

        total = con.execute(
            "SELECT COUNT(*) n FROM students"
        ).fetchone()["n"]

        present = con.execute(
            """
            SELECT COUNT(*) n
            FROM attendance
            WHERE attendance_date=?
            """,
            (today,)
        ).fetchone()["n"]

        recent = con.execute("""
            SELECT
                s.name,
                s.roll_no,
                a.attended_at,
                a.status

            FROM attendance a

            JOIN students s
            ON s.id = a.student_id

            WHERE a.attendance_date=?

            ORDER BY a.attended_at DESC

            LIMIT 8
        """, (today,)).fetchall()

        week = con.execute("""
            SELECT
                attendance_date,
                COUNT(*) total

            FROM attendance

            GROUP BY attendance_date

            ORDER BY attendance_date DESC

            LIMIT 7
        """).fetchall()

    return render_template(
        "index.html",
        total=total,
        present=present,
        absent=max(total - present, 0),
        recent=recent,
        week=week
    )


# =====================================================
# 12. STUDENTS PAGE
# =====================================================

@app.route("/students")
def students():

    with db() as con:

        rows = con.execute("""
            SELECT
                s.*,

                (
                    SELECT COUNT(*)
                    FROM attendance a
                    WHERE a.student_id=s.id

                ) AS days

            FROM students s

            ORDER BY s.name

        """).fetchall()

    return render_template(
        "students.html",
        students=rows
    )


# =====================================================
# 13. REGISTER STUDENT
# =====================================================

@app.route("/register", methods=["POST"])
def register():

    roll = request.form.get(
        "roll_no", ""
    ).strip()

    name = request.form.get(
        "name", ""
    ).strip()

    dept = request.form.get(
        "department", ""
    ).strip()

    year = request.form.get(
        "year", ""
    ).strip()

    images = request.form.getlist("images[]")

    if not roll or not name:

        return jsonify(
            success=False,
            message="Roll number and student name are required."
        ), 400

    if len(images) < 3:

        return jsonify(
            success=False,
            message="Capture at least 3 face samples for reliable registration."
        ), 400

    try:

        with db() as con:

            cur = con.execute("""
                INSERT INTO students
                (
                    roll_no,
                    name,
                    department,
                    year,
                    created_at
                )

                VALUES (?, ?, ?, ?, ?)

            """, (
                roll,
                name,
                dept,
                year,
                datetime.now().isoformat(timespec="seconds")
            ))

            student_id = cur.lastrowid

            con.commit()

        folder = FACE_DIR / str(student_id)

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        saved = 0

        for idx, item in enumerate(images):

            face = extract_face(
                decode_image(item)
            )

            if face is not None:

                cv2.imwrite(
                    str(folder / f"sample_{idx+1}.jpg"),
                    face
                )

                saved += 1

        if saved < 3:

            with db() as con:

                con.execute(
                    "DELETE FROM students WHERE id=?",
                    (student_id,)
                )

                con.commit()

            shutil.rmtree(
                folder,
                ignore_errors=True
            )

            return jsonify(
                success=False,
                message=(
                    "Face not detected in enough images. "
                    "Improve lighting and try again."
                )
            ), 400

        ok, message = train_model()

        return jsonify(
            success=True,
            message=(
                f"Student registered with {saved} face samples. "
                f"{message}"
            )
        )

    except sqlite3.IntegrityError:

        return jsonify(
            success=False,
            message="That roll number is already registered."
        ), 409

    except Exception as exc:

        return jsonify(
            success=False,
            message=f"Registration failed: {exc}"
        ), 500


# =====================================================
# 14. FACE RECOGNITION
# =====================================================

@app.route("/recognize", methods=["POST"])
def recognize():

    if not MODEL_PATH.exists():

        return jsonify(
            success=False,
            message="No trained model found. Register students first."
        ), 400

    if not hasattr(cv2, "face"):

        return jsonify(
            success=False,
            message="OpenCV face module is missing."
        ), 400

    try:

        data = request.get_json(silent=True) or {}

        image_data = data.get("image")

        image = decode_image(image_data)

        face = extract_face(image)

        if face is None:

            return jsonify(
                success=True,
                recognized=False,
                message="No face detected. Face the camera."
            )

        recognizer = cv2.face.LBPHFaceRecognizer_create()

        recognizer.read(
            str(MODEL_PATH)
        )

        label, confidence = recognizer.predict(face)

        # Lower LBPH confidence means a closer match.
        threshold = float(
            data.get("threshold", 65)
        )

        if confidence > threshold:

            return jsonify(
                success=True,
                recognized=False,
                message="Face not recognized. Please register or try again.",
                confidence=round(float(confidence), 1)
            )

        with db() as con:

            student = con.execute(
                "SELECT * FROM students WHERE id=?",
                (int(label),)
            ).fetchone()

        if not student:

            return jsonify(
                success=True,
                recognized=False,
                message="Student record not found."
            )

        newly_marked = mark_attendance(
            int(label)
        )

        return jsonify(
            success=True,
            recognized=True,
            newly_marked=newly_marked,
            name=student["name"],
            roll_no=student["roll_no"],
            message=(
                "Attendance marked successfully!"
                if newly_marked
                else "Attendance already marked today."
            ),
            confidence=round(float(confidence), 1)
        )

    except Exception as exc:

        return jsonify(
            success=False,
            message=f"Recognition error: {exc}"
        ), 500


# =====================================================
# 15. ATTENDANCE PAGE
# =====================================================

@app.route("/attendance")
def attendance():

    selected_date = request.args.get(
        "date",
        date.today().isoformat()
    )

    with db() as con:

        rows = con.execute("""
            SELECT
                s.roll_no,
                s.name,
                s.department,
                s.year,
                a.attended_at,
                a.status

            FROM attendance a

            JOIN students s
            ON s.id = a.student_id

            WHERE a.attendance_date=?

            ORDER BY a.attended_at DESC

        """, (selected_date,)).fetchall()

        total = con.execute(
            "SELECT COUNT(*) n FROM students"
        ).fetchone()["n"]

    return render_template(
        "attendance.html",
        rows=rows,
        selected_date=selected_date,
        total=total
    )


# =====================================================
# 16. EXPORT ATTENDANCE CSV
# =====================================================

@app.route("/export")
def export_csv():

    selected_date = request.args.get(
        "date",
        date.today().isoformat()
    )

    with db() as con:

        rows = con.execute("""
            SELECT
                s.roll_no,
                s.name,
                s.department,
                s.year,
                a.attended_at,
                a.status

            FROM attendance a

            JOIN students s
            ON s.id = a.student_id

            WHERE a.attendance_date=?

            ORDER BY s.roll_no

        """, (selected_date,)).fetchall()

    output = io.StringIO()

    writer = csv.writer(output)

    writer.writerow([
        "Roll Number",
        "Student Name",
        "Department",
        "Year",
        "Time",
        "Status"
    ])

    for row in rows:

        writer.writerow(list(row))

    return Response(
        "\ufeff" + output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition":
            f"attachment; filename=attendance_{selected_date}.csv"
        }
    )


# =====================================================
# 17. RETRAIN MODEL
# =====================================================

@app.route("/train", methods=["POST"])
def retrain():

    ok, message = train_model()

    return jsonify(
        success=ok,
        message=message
    ), (200 if ok else 400)


# =====================================================
# 18. DELETE STUDENT
# =====================================================

@app.route("/delete_student/<int:student_id>", methods=["POST"])
def delete_student(student_id):

    with db() as con:

        con.execute(
            "DELETE FROM attendance WHERE student_id=?",
            (student_id,)
        )

        con.execute(
            "DELETE FROM students WHERE id=?",
            (student_id,)
        )

        con.commit()

    shutil.rmtree(
        FACE_DIR / str(student_id),
        ignore_errors=True
    )

    if list(FACE_DIR.glob("*/*.jpg")):

        train_model()

    else:

        MODEL_PATH.unlink(missing_ok=True)

        LABELS_PATH.unlink(missing_ok=True)

    flash(
        "Student and related attendance records deleted.",
        "success"
    )

    return redirect(
        url_for("students")
    )


# =====================================================
# 19. CAMERA PAGE
# =====================================================

@app.route("/camera")
def camera():

    return render_template(
        "camera.html"
    )


# =====================================================
# 20. HEALTH CHECK
# =====================================================

@app.route("/health")
def health():

    return jsonify(
        status="ok",
        college="Vagdevi Degree College, Hanamkonda"
    )


# =====================================================
# 21. RUN APPLICATION LOCALLY
# =====================================================

if __name__ == "__main__":

    print("\nVagdevi Face Attendance is starting...")

    print(
        "Open http://127.0.0.1:5000 in your browser.\n"
    )

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )