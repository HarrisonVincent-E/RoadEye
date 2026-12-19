# RoadEye – AI-Based Traffic Violation Detection System

RoadEye is a computer vision-based traffic monitoring prototype designed to detect motorcycle traffic violations from road-facing dashcam and POV footage.

The system uses deep learning-based object detection to identify motorcycles, riders, and helmet violations. Once a violation is detected, RoadEye extracts the associated vehicle, detects its number plate, and uses Optical Character Recognition (OCR) to recognize the vehicle registration number.

The final output is a structured CSV containing the video timestamp, recognized license plate, and detected traffic violation.

## Key Features

- **Motorcycle Detection:** Identifies motorcycles in road footage.
- **Rider Detection:** Detects people associated with motorcycles.
- **Helmet Violation Detection:** Identifies potential cases of riders not wearing helmets.
- **Triple Riding Detection:** Flags motorcycles carrying three or more people.
- **Vehicle Cropping:** Extracts images of motorcycles associated with detected violations, including their riders where detected.
- **Number Plate Detection:** Detects Indian vehicle registration plates.
- **Optical Character Recognition:** Uses EasyOCR to recognize registration numbers.
- **Violation Annotation:** Generates annotated images highlighting detected violations.
- **CSV Report Generation:** Stores violation details, timestamps, registration numbers, and confidence scores.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLO | Object detection |
| PyTorch | Deep learning framework |
| OpenCV | Image and video processing |
| EasyOCR | Number plate text recognition |
| NumPy | Numerical operations |
| tqdm | Processing progress tracking |
| CSV | Structured result storage |

## System Architecture

RoadEye follows a sequential computer vision pipeline.

```text
Input Dashcam / POV Videos
          |
          v
     Frame Extraction
          |
          v
    Traffic Detection
          |
          v
    Violation Detection
     /             \
    v               v
 No Violation    Violation Found
                      |
                      v
                Vehicle Cropping
                      |
                      v
              Number Plate Detection
                      |
                      v
                  EasyOCR
                      |
                      v
               CSV Generation
                      |
                      v
              Final Violation Report
```

## Project Structure

```text
RoadEye/
│
├── models/
│   ├── yolov8s.pt
│   ├── best.pt
│   └── INPD_more_accuracy_n.pt
│
├── videos/
│   └── raw/
│
├── frames/
│   └── 001/
│
├── violations/
│   ├── vehicle_crops/
│   ├── plate_crops/
│   └── annotated_frames/
│
├── metadata/
│   ├── frame_extraction.csv
│   └── challan_records.csv
│
├── scripts/
│   └── extract_frames.py
│
├── process_violations.py
├── requirements.txt
└── README.md
```

*Generated output directories and model weights may be excluded from version control.*

## Models Used

| Model | Purpose |
|---|---|
| YOLOv8s | Motorcycle and person detection |
| Custom YOLO model (`best.pt`) | Helmet and no-helmet detection |
| INPD More Accuracy | Indian number plate detection |
| EasyOCR | Registration number recognition |

Model weights should be placed inside the `models/` directory with filenames matching those specified in the scripts.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/HarrisonVincent-E/RoadEye.git
cd RoadEye
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add model weights

Place the required model files inside the `models/` directory:

```text
models/
├── yolov8s.pt
├── best.pt
└── INPD_more_accuracy_n.pt
```

## Usage

RoadEye uses two main processing stages.

### Step 1: Extract frames

Place the source videos inside:

```text
videos/raw/
```

Run the frame extraction script:

```powershell
python scripts/extract_frames.py
```

The script extracts relevant frames and generates the associated metadata required by the violation detection pipeline.

### Step 2: Process violations

Run:

```powershell
python process_violations.py
```

The integrated processing script performs:

1. Motorcycle and rider detection.
2. Helmet violation and triple riding identification.
3. Violating vehicle cropping.
4. Number plate detection.
5. OCR-based registration number recognition.
6. Annotated image generation.
7. Final CSV generation.

## Output

The primary output is:

```text
metadata/challan_records.csv
```

### CSV Fields

| Field | Description |
|---|---|
| `vehicle_id` | Unique identifier for a vehicle detection |
| `video_id` | Source video folder |
| `source_frame` | Original extracted frame filename |
| `timestamp` | Timestamp in the source video |
| `license_plate` | OCR-recognized registration number |
| `ocr_confidence` | OCR recognition confidence |
| `violation` | Detected violation type |
| `rider_count` | Estimated number of riders |
| `vehicle_crop` | Path to the violating vehicle image |
| `plate_crop` | Path to the extracted number plate image |

### Example Output

| video_id | timestamp | license_plate | violation |
|---|---|---|---|
| 001 | 00:04:32.500 | TN45AB1234 | NO_HELMET |
| 001 | 00:08:14.200 | TN45CD5678 | TRIPLE_RIDING |
| 002 | 00:02:51.000 | TN45EF9012 | NO_HELMET;TRIPLE_RIDING |

If a number plate cannot be detected or recognized, the violation record is retained with an empty registration number.

## Current Limitations

- Detection performance depends on lighting, camera angle, video quality, and object visibility.
- Number plates that are blurred, obstructed, or too small may not be recognized.
- Rider-to-motorcycle association relies on bounding-box overlap and may produce incorrect associations.
- The current implementation does not track vehicles across consecutive frames. Repeated appearances of the same motorcycle may generate multiple records.
- OCR results may contain incorrect or incomplete registration numbers.
- Detection results require human verification before any enforcement action.

## Future Scope

- Implement object tracking to identify the same motorcycle across multiple frames.
- Improve rider-to-motorcycle association.
- Improve number plate recognition under challenging road conditions.
- Add support for additional traffic violations.
- Introduce confidence-based validation and duplicate detection.
- Develop a dashboard for reviewing detected violations and generating reports.
- Explore real-time traffic monitoring using dashcam footage.

## Disclaimer

RoadEye is an academic and research-oriented prototype developed to explore computer vision applications in traffic monitoring and violation detection.

The system is not an officially approved traffic enforcement solution. Its outputs are experimental and must be manually verified before being considered for any enforcement-related purpose.

## Author

**Harrison Vincent**

B.Sc. Statistics and Data Science  
Christ University

GitHub: [HarrisonVincent-E](https://github.com/HarrisonVincent-E)

---

*Developed using Python, YOLO, PyTorch, OpenCV, and EasyOCR.*
