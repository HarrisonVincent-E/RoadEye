
from pathlib import Path
import cv2
import csv
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parents[1]

FRAMES_DIR = BASE_DIR / "frames"
VIOLATIONS_DIR = BASE_DIR / "violations"
ANNOTATED_DIR = VIOLATIONS_DIR / "annotated_frames"
VEHICLE_CROPS_DIR = VIOLATIONS_DIR / "vehicle_crops"
METADATA_DIR = BASE_DIR / "metadata"

TRAFFIC_MODEL_PATH = BASE_DIR / "models" / "yolov8s.pt"
HELMET_MODEL_PATH = BASE_DIR / "models" / "best.pt"

MOTORCYCLE_CLASS = 3
PERSON_CLASS = 0

MOTORCYCLE_CONFIDENCE = 0.30
PERSON_CONFIDENCE = 0.40
HELMET_CONFIDENCE = 0.25

TRIPLE_RIDING_THRESHOLD = 3
CROP_MARGIN = 0.15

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


def box_center_inside(inner_box, outer_box):
    x1, y1, x2, y2 = inner_box
    ox1, oy1, ox2, oy2 = outer_box

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    return ox1 <= center_x <= ox2 and oy1 <= center_y <= oy2


def main():
    if not FRAMES_DIR.exists():
        raise FileNotFoundError(FRAMES_DIR)

    if not TRAFFIC_MODEL_PATH.exists():
        raise FileNotFoundError(TRAFFIC_MODEL_PATH)

    if not HELMET_MODEL_PATH.exists():
        raise FileNotFoundError(HELMET_MODEL_PATH)

    traffic_model = YOLO(str(TRAFFIC_MODEL_PATH))
    helmet_model = YOLO(str(HELMET_MODEL_PATH))

    print("Traffic classes:", traffic_model.names)
    print("Helmet classes:", helmet_model.names)

    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    VEHICLE_CROPS_DIR.mkdir(parents=True, exist_ok=True)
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

        annotated_folder = ANNOTATED_DIR / video_folder.name
        crops_folder = VEHICLE_CROPS_DIR / video_folder.name

        annotated_folder.mkdir(parents=True, exist_ok=True)
        crops_folder.mkdir(parents=True, exist_ok=True)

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
            helmet_boxes = []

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

            if helmet_result.boxes is not None:
                for box in helmet_result.boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    coordinates = box.xyxy[0].cpu().tolist()

                    class_name = helmet_model.names[class_id].lower()

                    if class_name not in {"helmet", "nohelmet"}:
                        continue

                    helmet_boxes.append({
                        "box": coordinates,
                        "class": class_name,
                        "confidence": confidence
                    })

            frame_violations = []

            for motorcycle_index, motorcycle_box in enumerate(motorcycle_boxes, start=1):
                motorcycle_area = expand_box(
                    motorcycle_box,
                    width,
                    height
                )

                associated_helmet_boxes = [
                    item for item in helmet_boxes
                    if box_center_inside(item["box"], motorcycle_area)
                ]

                nohelmet_count = sum(
                    item["class"] == "nohelmet"
                    for item in associated_helmet_boxes
                )

                helmet_count = sum(
                    item["class"] == "helmet"
                    for item in associated_helmet_boxes
                )

                rider_count = sum(
                    calculate_overlap(person_box, motorcycle_area) > 0.50
                    for person_box in person_boxes
                )

                violations = []

                if nohelmet_count > helmet_count and nohelmet_count > 0:
                    violations.append("NO_HELMET")

                if rider_count >= TRIPLE_RIDING_THRESHOLD:
                    violations.append("TRIPLE_RIDING")

                if not violations:
                    continue

                frame_violations.append({
                    "motorcycle_index": motorcycle_index,
                    "box": motorcycle_box,
                    "violations": violations,
                    "helmet_count": helmet_count,
                    "nohelmet_count": nohelmet_count,
                    "rider_count": rider_count
                })

            if frame_violations:
                for item in frame_violations:
                    motorcycle_box = item["box"]

                    crop_box = expand_box(
                        motorcycle_box,
                        width,
                        height,
                        CROP_MARGIN
                    )

                    x1, y1, x2, y2 = crop_box
                    vehicle_crop = image[y1:y2, x1:x2]

                    crop_name = (
                        f"{image_path.stem}_vehicle_"
                        f"{item['motorcycle_index']:02d}.jpg"
                    )

                    crop_path = crops_folder / crop_name

                    if vehicle_crop.size == 0:
                        continue

                    if not cv2.imwrite(str(crop_path), vehicle_crop):
                        continue

                    label = " + ".join(item["violations"])

                    cv2.rectangle(
                        annotated,
                        (int(motorcycle_box[0]), int(motorcycle_box[1])),
                        (int(motorcycle_box[2]), int(motorcycle_box[3])),
                        (0, 0, 255),
                        3
                    )

                    cv2.putText(
                        annotated,
                        label,
                        (int(motorcycle_box[0]), max(25, int(motorcycle_box[1]) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 0, 255),
                        2
                    )

                    records.append({
                        "video_folder": video_folder.name,
                        "frame_name": image_path.name,
                        "motorcycle_index": item["motorcycle_index"],
                        "violation_types": ", ".join(item["violations"]),
                        "rider_count": item["rider_count"],
                        "helmet_count": item["helmet_count"],
                        "nohelmet_count": item["nohelmet_count"],
                        "vehicle_crop": str(crop_path.relative_to(BASE_DIR))
                    })

                annotated_path = annotated_folder / image_path.name
                cv2.imwrite(str(annotated_path), annotated)

            if index % 100 == 0 or index == len(image_files):
                print(f"Processed {index}/{len(image_files)} frames")

    csv_path = METADATA_DIR / "violation_detections.csv"

    fieldnames = [
        "video_folder",
        "frame_name",
        "motorcycle_index",
        "violation_types",
        "rider_count",
        "helmet_count",
        "nohelmet_count",
        "vehicle_crop"
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print("\nViolation detection completed.")
    print(f"Violating motorcycles: {len(records)}")
    print(f"Annotated frames: {ANNOTATED_DIR}")
    print(f"Vehicle crops: {VEHICLE_CROPS_DIR}")
    print(f"Metadata: {csv_path}")


if __name__ == "__main__":
    main()
