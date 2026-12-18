
from pathlib import Path
import csv
import cv2
from tqdm import tqdm
from ultralytics import YOLO


BASE_DIR = Path(r"D:\GitHub\RoadEye")

INPUT_DIR = BASE_DIR / "frames"
ANNOTATED_DIR = BASE_DIR / "frames_with_plates"
CROPS_DIR = BASE_DIR / "plate_crops"
METADATA_DIR = BASE_DIR / "metadata"

MODEL_PATH = BASE_DIR / "models" / "license_plate_detector.pt"

CONFIDENCE = 0.25
IMAGE_SIZE = 960
CROP_PADDING = 0.05
JPEG_QUALITY = 95

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def get_video_folders():
    return sorted(
        [
            folder for folder in INPUT_DIR.iterdir()
            if folder.is_dir()
        ],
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


def create_crop(image, box):
    height, width = image.shape[:2]

    x1, y1, x2, y2 = box

    padding_x = int((x2 - x1) * CROP_PADDING)
    padding_y = int((y2 - y1) * CROP_PADDING)

    x1 = max(0, x1 - padding_x)
    y1 = max(0, y1 - padding_y)
    x2 = min(width, x2 + padding_x)
    y2 = min(height, y2 + padding_y)

    if x2 <= x1 or y2 <= y1:
        return None

    return image[y1:y2, x1:x2].copy()


def process_frame(
    image_path,
    video_folder,
    model,
    csv_writer,
    crop_counter
):
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read: {image_path}")
        return crop_counter

    results = model.predict(
        source=image,
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        verbose=False
    )

    result = results[0]
    annotated_image = image.copy()

    detections = []

    if result.boxes is not None:
        for detection in result.boxes:
            confidence = float(detection.conf[0])

            x1, y1, x2, y2 = (
                detection.xyxy[0]
                .cpu()
                .numpy()
                .astype(int)
                .tolist()
            )

            crop = create_crop(
                image,
                [x1, y1, x2, y2]
            )

            if crop is None:
                continue

            crop_counter += 1

            crop_filename = (
                f"{image_path.stem}_plate_{crop_counter:03d}.jpg"
            )

            crop_path = CROPS_DIR / video_folder / crop_filename

            crop_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            saved = cv2.imwrite(
                str(crop_path),
                crop,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )

            if not saved:
                print(f"Could not save crop: {crop_path}")
                continue

            cv2.rectangle(
                annotated_image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = f"Plate: {confidence:.2f}"

            cv2.putText(
                annotated_image,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            detections.append({
                "confidence": round(confidence, 4),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "crop_path": str(
                    crop_path.relative_to(BASE_DIR)
                )
            })

    annotated_folder = ANNOTATED_DIR / video_folder
    annotated_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    annotated_path = annotated_folder / image_path.name

    cv2.imwrite(
        str(annotated_path),
        annotated_image,
        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    )

    if detections:
        for detection in detections:
            csv_writer.writerow({
                "video_folder": video_folder,
                "source_frame": image_path.name,
                "plate_detected": True,
                "confidence": detection["confidence"],
                "x1": detection["x1"],
                "y1": detection["y1"],
                "x2": detection["x2"],
                "y2": detection["y2"],
                "annotated_frame": str(
                    annotated_path.relative_to(BASE_DIR)
                ),
                "plate_crop": detection["crop_path"]
            })
    else:
        csv_writer.writerow({
            "video_folder": video_folder,
            "source_frame": image_path.name,
            "plate_detected": False,
            "confidence": "",
            "x1": "",
            "y1": "",
            "x2": "",
            "y2": "",
            "annotated_frame": str(
                annotated_path.relative_to(BASE_DIR)
            ),
            "plate_crop": ""
        })

    return crop_counter


def main():
    for folder in [
        ANNOTATED_DIR,
        CROPS_DIR,
        METADATA_DIR
    ]:
        folder.mkdir(
            parents=True,
            exist_ok=True
        )

    if not INPUT_DIR.exists():
        print(f"Input directory not found: {INPUT_DIR}")
        return

    if not MODEL_PATH.exists():
        print(f"Model not found: {MODEL_PATH}")
        return

    video_folders = get_video_folders()

    if not video_folders:
        print("No numbered video folders found in frames/")
        return

    print(f"Video folders found: {len(video_folders)}")
    print("Loading number plate detection model...")

    model = YOLO(str(MODEL_PATH))

    metadata_path = (
        METADATA_DIR / "plate_detections.csv"
    )

    fieldnames = [
        "video_folder",
        "source_frame",
        "plate_detected",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "annotated_frame",
        "plate_crop"
    ]

    total_frames = sum(
        len(get_images(folder))
        for folder in video_folders
    )

    crop_counter = 0
    total_detections = 0

    with open(
        metadata_path,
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
                print(f"No images found in {video_folder}")
                continue

            print(
                f"\nProcessing video folder: {video_folder}"
            )

            folder_crop_count = crop_counter

            for image_path in tqdm(
                images,
                desc=f"Video {video_folder}",
                unit="frame"
            ):
                previous_count = crop_counter

                crop_counter = process_frame(
                    image_path,
                    video_folder,
                    model,
                    writer,
                    crop_counter
                )

                total_detections += (
                    crop_counter - previous_count
                )

            csv_file.flush()

            print(
                f"Folder {video_folder}: "
                f"{crop_counter - folder_crop_count} "
                f"plate crops saved"
            )

    print("\nPlate extraction completed.")
    print(f"Total plate crops: {total_detections}")
    print(f"Annotated frames: {ANNOTATED_DIR}")
    print(f"Plate crops: {CROPS_DIR}")
    print(f"Detection metadata: {metadata_path}")


if __name__ == "__main__":
    main()
