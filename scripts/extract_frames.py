
import cv2
import csv
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm

BASE_DIR = Path(r"D:\GitHub\RoadEye")

VIDEO_DIR = BASE_DIR / "videos" / "raw"
FRAMES_DIR = BASE_DIR / "frames"
CROPS_DIR = BASE_DIR / "vehicle_crops"
METADATA_DIR = BASE_DIR / "metadata"

VEHICLE_MODEL_PATH = BASE_DIR / "models" / "yolo26n-bdd100k-int8-640x384.onnx"
PLATE_MODEL_PATH = BASE_DIR / "models" / "license_plate_detector.pt"

MOTORCYCLE_CLASS = 6

VEHICLE_CONFIDENCE = 0.20
PLATE_CONFIDENCE = 0.25

VEHICLE_IMAGE_SIZE = (384, 640)
PLATE_IMAGE_SIZE = 960

CROP_PADDING = 0.10
PLATE_MARGIN = 0.10

JPEG_QUALITY = 95

def detect_motorcycles(model, frame):
    results = model.predict(
        source=frame,
        imgsz=VEHICLE_IMAGE_SIZE,
        conf=VEHICLE_CONFIDENCE,
        classes=[MOTORCYCLE_CLASS],
        verbose=False
    )

    detections = []

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            detections.append({
                "box": (x1, y1, x2, y2),
                "confidence": float(box.conf[0])
            })

    return detections

def detect_plates(model, frame):
    results = model.predict(
        source=frame,
        imgsz=PLATE_IMAGE_SIZE,
        conf=PLATE_CONFIDENCE,
        verbose=False
    )

    detections = []

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            detections.append({
                "box": (x1, y1, x2, y2),
                "confidence": float(box.conf[0])
            })

    return detections

def associate_plate(plate, motorcycle):
    px1, py1, px2, py2 = plate["box"]
    bx1, by1, bx2, by2 = motorcycle["box"]

    center_x = (px1 + px2) / 2
    center_y = (py1 + py2) / 2

    margin_x = (bx2 - bx1) * PLATE_MARGIN
    margin_y = (by2 - by1) * PLATE_MARGIN

    return (
        bx1 - margin_x <= center_x <= bx2 + margin_x
        and by1 - margin_y <= center_y <= by2 + margin_y
    )

def crop_vehicle(frame, box):
    height, width = frame.shape[:2]

    x1, y1, x2, y2 = box

    padding_x = int((x2 - x1) * CROP_PADDING)
    padding_y = int((y2 - y1) * CROP_PADDING)

    x1 = max(0, x1 - padding_x)
    y1 = max(0, y1 - padding_y)
    x2 = min(width, x2 + padding_x)
    y2 = min(height, y2 + padding_y)

    return frame[y1:y2, x1:x2]

def process_video(
    video_path,
    folder_number,
    vehicle_model,
    plate_model,
    frame_writer,
    crop_writer
):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Could not open {video_path.name}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_dir = FRAMES_DIR / folder_number
    crop_dir = CROPS_DIR / folder_number

    frame_dir.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)

    frame_number = 0
    saved_frames = 0

    progress = tqdm(
        total=total_frames,
        desc=f"Processing {video_path.name}"
    )

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        motorcycles = detect_motorcycles(vehicle_model, frame)
        plates = detect_plates(plate_model, frame)

        qualifying_pairs = []

        for motorcycle in motorcycles:
            for plate in plates:
                if associate_plate(plate, motorcycle):
                    qualifying_pairs.append((motorcycle, plate))

        if qualifying_pairs:
            frame_name = f"frame_{frame_number:08d}.jpg"
            frame_path = frame_dir / frame_name

            cv2.imwrite(
                str(frame_path),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )

            saved_frames += 1

            for index, (motorcycle, plate) in enumerate(
                qualifying_pairs, start=1
            ):
                crop = crop_vehicle(frame, motorcycle["box"])

                crop_name = (
                    f"frame_{frame_number:08d}_vehicle_{index:02d}.png"
                )

                cv2.imwrite(
                    str(crop_dir / crop_name),
                    crop
                )

                mx1, my1, mx2, my2 = motorcycle["box"]
                px1, py1, px2, py2 = plate["box"]

                crop_writer.writerow([
                    video_path.name,
                    folder_number,
                    frame_number,
                    round(frame_number / fps, 3) if fps > 0 else 0,
                    crop_name,
                    motorcycle["confidence"],
                    plate["confidence"],
                    mx1, my1, mx2, my2,
                    px1, py1, px2, py2
                ])

            frame_writer.writerow([
                video_path.name,
                folder_number,
                frame_number,
                round(frame_number / fps, 3) if fps > 0 else 0,
                frame_name,
                len(qualifying_pairs)
            ])

        frame_number += 1
        progress.update(1)

    progress.close()
    cap.release()

    print(f"{video_path.name}: Saved {saved_frames} qualifying frames")

def main():
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    vehicle_model = YOLO(str(VEHICLE_MODEL_PATH))
    plate_model = YOLO(str(PLATE_MODEL_PATH))

    videos = sorted(
        [
            file for file in VIDEO_DIR.iterdir()
            if file.suffix.lower() in {
                ".mp4", ".avi", ".mov", ".mkv", ".webm"
            }
        ]
    )

    with open(
        METADATA_DIR / "frame_extraction.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as frame_file, open(
        METADATA_DIR / "vehicle_crops.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as crop_file:

        frame_writer = csv.writer(frame_file)
        crop_writer = csv.writer(crop_file)

        frame_writer.writerow([
            "video_name",
            "video_folder",
            "frame_number",
            "timestamp_seconds",
            "saved_frame",
            "qualifying_motorcycles"
        ])

        crop_writer.writerow([
            "video_name",
            "video_folder",
            "frame_number",
            "timestamp_seconds",
            "crop_name",
            "motorcycle_confidence",
            "plate_confidence",
            "motorcycle_x1",
            "motorcycle_y1",
            "motorcycle_x2",
            "motorcycle_y2",
            "plate_x1",
            "plate_y1",
            "plate_x2",
            "plate_y2"
        ])

        for index, video_path in enumerate(videos, start=1):
            process_video(
                video_path,
                f"{index:03d}",
                vehicle_model,
                plate_model,
                frame_writer,
                crop_writer
            )

if __name__ == "__main__":
    main()