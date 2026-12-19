
from pathlib import Path
import csv
import re
import cv2
import easyocr
from tqdm import tqdm
from ultralytics import YOLO


BASE_DIR = Path(r"D:\GitHub\RoadEye")

INPUT_DIR = BASE_DIR / "frames"
MODELS_DIR = BASE_DIR / "models"

VIOLATIONS_DIR = BASE_DIR / "violations"
VEHICLE_CROPS_DIR = VIOLATIONS_DIR / "vehicle_crops"
PLATE_CROPS_DIR = VIOLATIONS_DIR / "plate_crops"
ANNOTATED_DIR = VIOLATIONS_DIR / "annotated_frames"

METADATA_DIR = BASE_DIR / "metadata"
FRAME_METADATA_PATH = METADATA_DIR / "frame_extraction.csv"
OUTPUT_CSV = METADATA_DIR / "challan_records.csv"

TRAFFIC_MODEL_PATH = MODELS_DIR / "yolov8s.pt"
HELMET_MODEL_PATH = MODELS_DIR / "best.pt"
PLATE_MODEL_PATH = MODELS_DIR / "INPD_more_accuracy_n.pt"

TRAFFIC_CONFIDENCE = 0.30
PERSON_CONFIDENCE = 0.40
HELMET_CONFIDENCE = 0.25
PLATE_CONFIDENCE = 0.25

TRAFFIC_IMAGE_SIZE = 640
HELMET_IMAGE_SIZE = 640
PLATE_IMAGE_SIZE = 960

CROP_PADDING = 0.15
JPEG_QUALITY = 95

MOTORCYCLE_CLASS = 3
PERSON_CLASS = 0

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def get_video_folders():
    if not INPUT_DIR.exists():
        return []

    return sorted(
        [folder for folder in INPUT_DIR.iterdir() if folder.is_dir()],
        key=lambda folder: folder.name.lower()
    )


def get_images(folder):
    return sorted(
        [
            path for path in folder.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=lambda path: str(path).lower()
    )


def load_frame_metadata():
    metadata = {}

    if not FRAME_METADATA_PATH.exists():
        print("Warning: frame_extraction.csv not found.")
        print("Video timestamps will be left blank.")
        return metadata

    with open(
        FRAME_METADATA_PATH,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        for row in reader:
            video_folder = row.get("video_folder", "")
            saved_frame = row.get("saved_frame", "")
            timestamp = row.get("timestamp_seconds", "")

            if not video_folder or not saved_frame:
                continue

            key = (
                video_folder,
                Path(saved_frame.replace("\\", "/")).name
            )

            metadata[key] = timestamp

    return metadata


def format_timestamp(timestamp):
    if timestamp == "" or timestamp is None:
        return ""

    try:
        total_milliseconds = round(float(timestamp) * 1000)

        hours = total_milliseconds // 3600000
        minutes = (total_milliseconds % 3600000) // 60000
        seconds = (total_milliseconds % 60000) // 1000
        milliseconds = total_milliseconds % 1000

        return (
            f"{hours:02d}:{minutes:02d}:"
            f"{seconds:02d}.{milliseconds:03d}"
        )

    except (ValueError, TypeError):
        return ""


def get_box(detection):
    return (
        detection.xyxy[0]
        .cpu()
        .numpy()
        .astype(int)
        .tolist()
    )


def box_intersection_ratio(inner_box, outer_box):
    ix1, iy1, ix2, iy2 = inner_box
    ox1, oy1, ox2, oy2 = outer_box

    x1 = max(ix1, ox1)
    y1 = max(iy1, oy1)
    x2 = min(ix2, ox2)
    y2 = min(iy2, oy2)

    if x2 <= x1 or y2 <= y1:
        return 0

    intersection = (x2 - x1) * (y2 - y1)
    inner_area = max(1, (ix2 - ix1) * (iy2 - iy1))

    return intersection / inner_area


def center_inside_expanded_box(inner_box, outer_box, padding=0.25):
    x1, y1, x2, y2 = inner_box
    ox1, oy1, ox2, oy2 = outer_box

    width = ox2 - ox1
    height = oy2 - oy1

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    return (
        ox1 - width * padding <= center_x <= ox2 + width * padding
        and oy1 - height * padding <= center_y <= oy2 + height * padding
    )


def get_associated_people(motorcycle_box, person_detections):
    associated = []

    for detection in person_detections:
        person_box = get_box(detection)

        overlap = box_intersection_ratio(
            person_box,
            motorcycle_box
        )

        if overlap >= 0.50 or center_inside_expanded_box(
            person_box,
            motorcycle_box,
            padding=0.25
        ):
            associated.append(person_box)

    return associated


def get_helmet_counts(motorcycle_box, helmet_detections, helmet_names):
    helmet_count = 0
    nohelmet_count = 0

    for detection in helmet_detections:
        class_id = int(detection.cls[0])
        class_name = str(helmet_names[class_id]).lower().replace("_", "")

        helmet_box = get_box(detection)

        if not center_inside_expanded_box(
            helmet_box,
            motorcycle_box,
            padding=0.50
        ):
            continue

        if class_name == "helmet":
            helmet_count += 1

        elif class_name in {"nohelmet", "withouthelmet"}:
            nohelmet_count += 1

    return helmet_count, nohelmet_count


def get_vehicle_crop(image, motorcycle_box, person_boxes):
    height, width = image.shape[:2]

    boxes = [motorcycle_box] + person_boxes

    x1 = min(box[0] for box in boxes)
    y1 = min(box[1] for box in boxes)
    x2 = max(box[2] for box in boxes)
    y2 = max(box[3] for box in boxes)

    padding_x = int((x2 - x1) * CROP_PADDING)
    padding_y = int((y2 - y1) * CROP_PADDING)

    x1 = max(0, x1 - padding_x)
    y1 = max(0, y1 - padding_y)
    x2 = min(width, x2 + padding_x)
    y2 = min(height, y2 + padding_y)

    if x2 <= x1 or y2 <= y1:
        return None

    return image[y1:y2, x1:x2].copy()


def detect_plate(vehicle_crop, plate_model, reader):
    results = plate_model.predict(
        source=vehicle_crop,
        conf=PLATE_CONFIDENCE,
        imgsz=PLATE_IMAGE_SIZE,
        verbose=False
    )

    if results[0].boxes is None or len(results[0].boxes) == 0:
        return "", "", None, 0.0

    detections = sorted(
        results[0].boxes,
        key=lambda detection: float(detection.conf[0]),
        reverse=True
    )

    best_detection = detections[0]

    confidence = float(best_detection.conf[0])
    x1, y1, x2, y2 = get_box(best_detection)

    height, width = vehicle_crop.shape[:2]

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(width, x2)
    y2 = min(height, y2)

    if x2 <= x1 or y2 <= y1:
        return "", "", None, confidence

    plate_crop = vehicle_crop[y1:y2, x1:x2].copy()

    if plate_crop.size == 0:
        return "", "", None, confidence

    ocr_results = reader.readtext(
        plate_crop,
        detail=1,
        paragraph=False
    )

    recognized_text = ""
    ocr_confidence = 0.0

    if ocr_results:
        best_ocr = max(
            ocr_results,
            key=lambda result: result[2]
        )

        recognized_text = re.sub(
            r"[^A-Z0-9]",
            "",
            best_ocr[1].upper()
        )

        ocr_confidence = float(best_ocr[2])

    return recognized_text, plate_crop, plate_crop, ocr_confidence


def process_frame(
    image_path,
    video_folder,
    timestamp,
    traffic_model,
    helmet_model,
    plate_model,
    reader,
    csv_writer,
    vehicle_counter
):
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read: {image_path}")
        return vehicle_counter

    traffic_results = traffic_model.predict(
        source=image,
        conf=TRAFFIC_CONFIDENCE,
        imgsz=TRAFFIC_IMAGE_SIZE,
        verbose=False
    )

    helmet_results = helmet_model.predict(
        source=image,
        conf=HELMET_CONFIDENCE,
        imgsz=HELMET_IMAGE_SIZE,
        verbose=False
    )

    traffic_detections = traffic_results[0].boxes
    helmet_detections = helmet_results[0].boxes

    if traffic_detections is None:
        return vehicle_counter

    if helmet_detections is None:
        helmet_detections = []

    motorcycles = []
    people = []

    for detection in traffic_detections:
        class_id = int(detection.cls[0])
        confidence = float(detection.conf[0])

        if class_id == MOTORCYCLE_CLASS and confidence >= TRAFFIC_CONFIDENCE:
            motorcycles.append(detection)

        elif class_id == PERSON_CLASS and confidence >= PERSON_CONFIDENCE:
            people.append(detection)

    annotated_image = image.copy()

    for motorcycle_index, motorcycle in enumerate(motorcycles, start=1):
        motorcycle_box = get_box(motorcycle)

        person_boxes = get_associated_people(
            motorcycle_box,
            people
        )

        rider_count = len(person_boxes)

        helmet_count, nohelmet_count = get_helmet_counts(
            motorcycle_box,
            helmet_detections,
            helmet_model.names
        )

        violations = []

        if nohelmet_count > helmet_count and nohelmet_count > 0:
            violations.append("NO_HELMET")

        if rider_count >= 3:
            violations.append("TRIPLE_RIDING")

        if not violations:
            continue

        vehicle_crop = get_vehicle_crop(
            image,
            motorcycle_box,
            person_boxes
        )

        if vehicle_crop is None:
            continue

        vehicle_counter += 1

        vehicle_id = (
            f"{video_folder}_"
            f"{image_path.stem}_"
            f"{motorcycle_index:02d}"
        )

        vehicle_filename = f"{vehicle_id}.jpg"

        vehicle_path = (
            VEHICLE_CROPS_DIR / video_folder / vehicle_filename
        )

        vehicle_path.parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(
            str(vehicle_path),
            vehicle_crop,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        )

        license_plate, plate_crop, _, ocr_confidence = detect_plate(
            vehicle_crop,
            plate_model,
            reader
        )

        plate_path = ""

        if plate_crop is not None:
            plate_path = (
                PLATE_CROPS_DIR / video_folder /
                f"{vehicle_id}_plate.jpg"
            )

            plate_path.parent.mkdir(parents=True, exist_ok=True)

            cv2.imwrite(
                str(plate_path),
                plate_crop,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )

            plate_path = str(plate_path.relative_to(BASE_DIR))

        x1, y1, x2, y2 = motorcycle_box

        cv2.rectangle(
            annotated_image,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2
        )

        cv2.putText(
            annotated_image,
            " + ".join(violations),
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

        csv_writer.writerow({
            "vehicle_id": vehicle_id,
            "video_id": video_folder,
            "source_frame": image_path.name,
            "timestamp": timestamp,
            "license_plate": license_plate,
            "ocr_confidence": round(ocr_confidence, 4),
            "violation": ";".join(violations),
            "rider_count": rider_count,
            "vehicle_crop": str(vehicle_path.relative_to(BASE_DIR)),
            "plate_crop": plate_path
        })

    if motorcycles:
        annotated_folder = ANNOTATED_DIR / video_folder
        annotated_folder.mkdir(parents=True, exist_ok=True)

        annotated_path = annotated_folder / image_path.name

        cv2.imwrite(
            str(annotated_path),
            annotated_image,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        )

    return vehicle_counter


def main():
    for folder in [
        VEHICLE_CROPS_DIR,
        PLATE_CROPS_DIR,
        ANNOTATED_DIR,
        METADATA_DIR
    ]:
        folder.mkdir(parents=True, exist_ok=True)

    if not INPUT_DIR.exists():
        print(f"Input directory not found: {INPUT_DIR}")
        return

    for model_path in [
        TRAFFIC_MODEL_PATH,
        HELMET_MODEL_PATH,
        PLATE_MODEL_PATH
    ]:
        if not model_path.exists():
            print(f"Model not found: {model_path}")
            return

    video_folders = get_video_folders()

    if not video_folders:
        print("No video folders found in frames/")
        return

    print("Loading models...")

    traffic_model = YOLO(str(TRAFFIC_MODEL_PATH))
    helmet_model = YOLO(str(HELMET_MODEL_PATH))
    plate_model = YOLO(str(PLATE_MODEL_PATH))

    print("Loading EasyOCR...")

    reader = easyocr.Reader(
        ["en"],
        gpu=False
    )

    frame_metadata = load_frame_metadata()

    fieldnames = [
        "vehicle_id",
        "video_id",
        "source_frame",
        "timestamp",
        "license_plate",
        "ocr_confidence",
        "violation",
        "rider_count",
        "vehicle_crop",
        "plate_crop"
    ]

    vehicle_counter = 0

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for video_folder_path in video_folders:
            video_folder = video_folder_path.name
            images = get_images(video_folder_path)

            if not images:
                continue

            print(f"\nProcessing video: {video_folder}")

            for image_path in tqdm(
                images,
                desc=f"Video {video_folder}",
                unit="frame"
            ):
                timestamp_seconds = frame_metadata.get(
                    (video_folder, image_path.name),
                    ""
                )

                timestamp = format_timestamp(timestamp_seconds)

                vehicle_counter = process_frame(
                    image_path,
                    video_folder,
                    timestamp,
                    traffic_model,
                    helmet_model,
                    plate_model,
                    reader,
                    writer,
                    vehicle_counter
                )

                csv_file.flush()

    print("\nProcessing completed.")
    print(f"Violating vehicle detections: {vehicle_counter}")
    print(f"Final CSV: {OUTPUT_CSV}")
    print(f"Vehicle crops: {VEHICLE_CROPS_DIR}")
    print(f"Plate crops: {PLATE_CROPS_DIR}")
    print(f"Annotated frames: {ANNOTATED_DIR}")


if __name__ == "__main__":
    main()
