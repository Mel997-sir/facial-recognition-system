# 🔐 Facial Recognition System for Corporate Identity Verification

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8-green)
![DeepFace](https://img.shields.io/badge/DeepFace-0.0.79-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

A real-time facial recognition system built to verify director identities during virtual board meetings. Developed and deployed at the **Business Registration Service (BRS)**, this system replaced manual identity checks with an automated AI-powered solution.

---

## 📸 Demo

> The system detects faces in real-time via webcam, matches them against a registered director database, and displays verification status with confidence scores.

---

## 🚀 Features

- ✅ Real-time face detection using OpenCV Haar Cascades
- ✅ Identity verification using DeepFace + FaceNet model
- ✅ Director registration and database management
- ✅ Confidence score display per verification
- ✅ Automatic verification logging to JSON
- ✅ Snapshot capture during live sessions
- ✅ Clean CLI interface for easy operation

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Face detection & video capture |
| DeepFace | Deep learning face verification |
| FaceNet | Face embedding model |
| NumPy | Array and image processing |
| JSON | Verification log storage |

---

## 📁 Project Structure

```
facial-recognition-system/
│
├── face_recognition_system.py   # Main application
├── requirements.txt             # Dependencies
├── director_database/           # Registered director photos (auto-created)
├── verification_logs/           # JSON logs of verifications (auto-created)
└── README.md                    # Project documentation
```

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/facial-recognition-system.git
cd facial-recognition-system
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### Run the system
```bash
python face_recognition_system.py
```

### Option 1 — Register a Director
```
Enter choice: 1
Enter director's full name: John Doe
Enter path to director's photo: /path/to/photo.jpg
```

### Option 2 — Start Live Verification
```
Enter choice: 2
```
- The webcam will open and begin detecting faces
- Press **'s'** to save a snapshot
- Press **'q'** to quit

---

## 📊 How It Works

1. **Face Detection** — OpenCV Haar Cascade detects faces in each video frame
2. **Face Embedding** — DeepFace extracts facial features using the FaceNet model
3. **Identity Matching** — Extracted features are compared against the director database using cosine similarity
4. **Result Display** — Verification status and confidence score are overlaid on the video feed
5. **Logging** — All verification attempts are saved to a JSON log file

---

## 🔧 Configuration

You can adjust these settings at the top of `face_recognition_system.py`:

```python
MODEL_NAME = "Facenet"          # Face embedding model
DETECTOR_BACKEND = "opencv"     # Face detector
DISTANCE_METRIC = "cosine"      # Similarity metric
CONFIDENCE_THRESHOLD = 0.40     # Match sensitivity
```

---

## 📝 Use Case

This system was originally built for the **Business Registration Service (BRS)** to verify the identities of company directors during virtual board meetings. It ensured that only authorized personnel could participate in high-level governance decisions conducted remotely.

---

## 👨‍💻 Author

**Silingi Melvin Mmbuka**
- 📧 Available on request
- 💼 [LinkedIn](https://linkedin.com/in/melvin-mmbuka)
- 🌍 Nairobi, Kenya

---

## 📄 License

This project is licensed under the MIT License.
