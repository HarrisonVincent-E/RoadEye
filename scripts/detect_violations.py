
from pathlib import Path
import cv2
import csv
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parents[1]

FRAMES_DIR = BASE_DIR / "frames"
VIOLATIONS_DIR = BASE_DIR / "violations"
METADATA_DIR = BASE_DIR / "metadata"

TRAFFIC_MODEL_PATH = BASE_DIR / "models" / "yolov8s.pt"
HELMET_MODEL_PATH = BASE_DIR / "models" / "best.pt"

MOTORCYCLE_CLASS = 3
PERSON_CLASS = 0

MOTORCYCLE_CONFIDENCE = 0.30
PERSON_CONFIDENCE = 0.40
HELMET_CONFIDENCE = 0.25

TRIPLE_RIDING_THRESHOLD = 3

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def expand_box(box, width, height, margin=0.05):
    x1, y1, x2, y2 = box
    box_width = x2 - x1
    box_height = y2 - y1

    return (
        max(0, int(x1 - box_width * margin)),
        max(0, int(y1 - box_height * margin)),
        min(width, int(x2 + box_width * margin)),
        min(height, int(y2 + box_height * margin))
    )

def calculate_overlap(person_box, motorcycle_box):
    px1, py1, px2, py2 = person_box
    mx1, my1, mx2, my2 = motorcycle_box

    ix1 = max(px1, mx1)
    iy1 = max(py1, my1)
    ix2 = min(px2, mx2)
    iy2 = min(py2, my2)

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    person_area = max(1, (px2 - px1) * (py2 - py1))

    return intersection / person_area

def main():
    if not TRAFFIC_MODEL_PATH.exists():
        raise FileNotFoundError(TRAFFIC_MODEL_PATH)

    if not HELMET_MODEL_PATH.exists():
        raise FileNotFoundError(HELMET_MODEL_PATH)

    traffic_model = YOLO(str(TRAFFIC_MODEL_PATH))
    helmet_model = YOLO(str(HELMET_MODEL_PATH))

    print("Traffic classes:", traffic_model.names)
    print("Helmet classes:", helmet_model.names)

    VIOLATIONS_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    records = []

    video_folders = sorted(
        folder for folder in FRAMES_DIR.iterdir()
        if folder.is_dir()
    )

    for video_folder in video_folders:
        image_files = sorted(
            file for file in video_folder.iterdir()
            if file.suffix.lower() in IMAGE_EXTENSIONS
        )

        if not image_files:
            continue

        output_folder = VIOLATIONS_DIR / video_folder.name
        output_folder.mkdir(parents=True, exist_ok=True)

        print(f"\nProcessing {video_folder.name}: {len(image_files)} frames")

        for index, image_path in enumerate(image_files, start=1):
            image = cv2.imread(str(image_path))

            if image is None:
                continue

            height, width = image.shape[:2]

            traffic_result = traffic_model.predict(
                image,
                conf=0.25,
                verbose=False
            )[0]

            helmet_result = helmet_model.predict(
                image,
                conf=HELMET_CONFIDENCE,
                verbose=False
            )[0]

            motorcycle_boxes = []
            person_boxes = []

            annotated = traffic_result.plot()

            if traffic_result.boxes is not None:
                for box in traffic_result.boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    coordinates = box.xyxy[0].cpu().tolist()

                    if class_id == MOTORCYCLE_CLASS and confidence >= MOTORCYCLE_CONFIDENCE:
                        motorcycle_boxes.append(coordinates)

                    elif class_id == PERSON_CLASS and confidence >= PERSON_CONFIDENCE:
                        person_boxes.append(coordinates)

            helmet_count = 0
            nohelmet_count = 0

            if helmet_result.boxes is not None:
                for box in helmet_result.boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    coordinates = box.xyxy[0].cpu().tolist()

                    class_name = helmet_model.names[class_id].lower()

                    if class_name == "helmet":
                        helmet_count += 1
                        color = (0, 255, 0)

                    elif class_name == "nohelmet":
                        nohelmet_count += 1
                        color = (0, 0, 255)

                    else:
                        continue

                    x1, y1, x2, y2 = map(int, coordinates)

                    cv2.rectangle(
                        annotated,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2
                    )

                    cv2.putText(
                        annotated,
                        f"{class_name} {confidence:.2f}",
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )

            violations = []

            if motorcycle_boxes and nohelmet_count > helmet_count:
                violations.append("NO_HELMET")

            triple_riding_detected = False

            for motorcycle_box in motorcycle_boxes:
                expanded_box = expand_box(
                    motorcycle_box,
                    width,
                    height
                )

                rider_count = sum(
                    calculate_overlap(person_box, expanded_box) > 0.50
                    for person_box in person_boxes
                )

                if rider_count >= TRIPLE_RIDING_THRESHOLD:
                    triple_riding_detected = True
                    break

            if triple_riding_detected:
                violations.append("TRIPLE_RIDING")

            if violations:
                label = " + ".join(violations)

                cv2.putText(
                    annotated,
                    label,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

                output_path = output_folder / image_path.name

                if cv2.imwrite(str(output_path), annotated):
                    records.append({
                        "video_folder": video_folder.name,
                        "frame_name": image_path.name,
                        "violation_types": ", ".join(violations),
                        "motorcycle_count": len(motorcycle_boxes),
                        "person_count": len(person_boxes),
                        "helmet_count": helmet_count,
                        "nohelmet_count": nohelmet_count,
                        "output_path": str(output_path.relative_to(BASE_DIR))
                    })

            if index % 100 == 0 or index == len(image_files):
                print(f"Processed {index}/{len(image_files)} frames")

    csv_path = METADATA_DIR / "violation_detections.csv"

    fieldnames = [
        "video_folder",
        "frame_name",
        "violation_types",
        "motorcycle_count",
        "person_count",
        "helmet_count",
        "nohelmet_count",
        "output_path"
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print("\nViolation detection completed.")
    print(f"Frames containing violations: {len(records)}")
    print(f"Results saved to: {VIOLATIONS_DIR}")
    print(f"Metadata saved to: {csv_path}")

if __name__ == "__main__":
    main()
