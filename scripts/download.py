import csv
import logging
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yt_dlp


BASE_DIR = Path(__file__).resolve().parent.parent

URL_FILE = BASE_DIR / "urls.txt"
VIDEO_DIR = BASE_DIR / "videos" / "raw"
METADATA_DIR = BASE_DIR / "metadata"

CSV_FILE = METADATA_DIR / "videos_metadata.csv"
ARCHIVE_FILE = METADATA_DIR / "download_archive.txt"
LOG_FILE = METADATA_DIR / "download.log"

MAX_HEIGHT = 1080

CSV_COLUMNS = [
    "Video Number",
    "Video ID",
    "Title",
    "URL",
    "Channel",
    "Uploader",
    "Upload Date",
    "Duration (seconds)",
    "Resolution",
    "FPS",
    "Views",
    "Likes",
    "License",
    "Tags",
    "Description",
    "Filename",
    "File Size (bytes)",
    "Download Date"
]


def setup_directories():
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, encoding="utf-8"),
            logging.StreamHandler()
        ]
    )


def extract_video_id(url):
    parsed = urlparse(url)
    domain = parsed.netloc.lower().split(":")[0]

    if domain not in {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
        "www.youtu.be",
        "youtube-nocookie.com",
        "www.youtube-nocookie.com"
    }:
        return None

    video_id = None

    if domain in {"youtu.be", "www.youtu.be"}:
        video_id = parsed.path.strip("/").split("/")[0]

    elif parsed.path == "/watch":
        video_id = parse_qs(parsed.query).get("v", [None])[0]

    else:
        match = re.match(
            r"^/(?:shorts|embed|live)/([^/?]+)",
            parsed.path
        )

        if match:
            video_id = match.group(1)

    if video_id and re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        return video_id

    return None


def load_urls():
    if not URL_FILE.exists():
        logging.error("urls.txt was not found in the project root.")
        return []

    urls = []
    seen_ids = set()

    with open(URL_FILE, "r", encoding="utf-8") as file:
        for line in file:
            url = line.strip()

            if not url or url.startswith("#"):
                continue

            video_id = extract_video_id(url)

            if not video_id:
                logging.warning("Invalid YouTube URL skipped: %s", url)
                continue

            if video_id in seen_ids:
                continue

            seen_ids.add(video_id)
            urls.append((url, video_id))

    return urls


def load_existing_csv_ids():
    video_ids = set()

    if not CSV_FILE.exists() or CSV_FILE.stat().st_size == 0:
        return video_ids

    with open(CSV_FILE, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        if "Video ID" not in (reader.fieldnames or []):
            raise ValueError(
                "Existing CSV does not contain a 'Video ID' column."
            )

        for row in reader:
            if row.get("Video ID"):
                video_ids.add(row["Video ID"].strip())

    return video_ids


def load_archive_ids():
    video_ids = set()

    if not ARCHIVE_FILE.exists():
        return video_ids

    with open(ARCHIVE_FILE, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()

            if len(parts) >= 2:
                video_ids.add(parts[-1])

    return video_ids


def get_next_video_number():
    highest_number = 0

    if CSV_FILE.exists() and CSV_FILE.stat().st_size > 0:
        with open(CSV_FILE, "r", newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)

            for row in reader:
                try:
                    number = int(row.get("Video Number", 0))
                    highest_number = max(highest_number, number)
                except (ValueError, TypeError):
                    continue

    for path in VIDEO_DIR.iterdir():
        if path.is_file():
            match = re.fullmatch(r"(\d+)", path.stem)

            if match:
                highest_number = max(
                    highest_number,
                    int(match.group(1))
                )

    return highest_number + 1


def find_downloaded_file(video_number):
    candidates = [
        path for path in VIDEO_DIR.glob(f"{video_number}.*")
        if path.is_file()
        and path.suffix.lower() not in {
            ".part",
            ".ytdl",
            ".json",
            ".vtt",
            ".srt",
            ".description"
        }
    ]

    if not candidates:
        return None

    candidates.sort(
        key=lambda path: (
            path.suffix.lower() != ".mp4",
            path.name
        )
    )

    return candidates[0]


def get_resolution(info):
    height = info.get("height")
    width = info.get("width")

    if height and width:
        return f"{width}x{height}"

    requested_downloads = info.get("requested_downloads") or []

    heights = [
        item.get("height")
        for item in requested_downloads
        if item.get("height")
    ]

    widths = [
        item.get("width")
        for item in requested_downloads
        if item.get("width")
    ]

    if heights and widths:
        return f"{max(widths)}x{max(heights)}"

    return info.get("resolution", "Unknown")


def format_upload_date(upload_date):
    if not upload_date:
        return ""

    try:
        return datetime.strptime(
            upload_date,
            "%Y%m%d"
        ).strftime("%Y-%m-%d")
    except ValueError:
        return upload_date


def append_metadata(info, video_number, video_id, url, video_path):
    if CSV_FILE.exists() and CSV_FILE.stat().st_size > 0:
        with open(CSV_FILE, "r", newline="", encoding="utf-8-sig") as file:
            reader = csv.reader(file)
            existing_header = next(reader, [])

        if existing_header != CSV_COLUMNS:
            raise ValueError(
                "The existing CSV has a different column structure. "
                "It has been left unchanged."
            )

    tags = info.get("tags") or []

    metadata = {
        "Video Number": video_number,
        "Video ID": video_id,
        "Title": info.get("title", ""),
        "URL": info.get("webpage_url") or url,
        "Channel": info.get("channel") or "",
        "Uploader": info.get("uploader") or "",
        "Upload Date": format_upload_date(info.get("upload_date")),
        "Duration (seconds)": info.get("duration", ""),
        "Resolution": get_resolution(info),
        "FPS": info.get("fps", ""),
        "Views": info.get("view_count", ""),
        "Likes": info.get("like_count", ""),
        "License": info.get("license", ""),
        "Tags": "; ".join(str(tag) for tag in tags),
        "Description": info.get("description", ""),
        "Filename": video_path.name,
        "File Size (bytes)": video_path.stat().st_size,
        "Download Date": datetime.now().astimezone().isoformat(
            timespec="seconds"
        )
    }

    write_header = (
        not CSV_FILE.exists()
        or CSV_FILE.stat().st_size == 0
    )

    with open(
        CSV_FILE,
        "a",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=CSV_COLUMNS
        )

        if write_header:
            writer.writeheader()

        writer.writerow(metadata)


def update_archive(video_id):
    with open(ARCHIVE_FILE, "a", encoding="utf-8") as file:
        file.write(f"youtube {video_id}\n")


def download_video(url, video_id, video_number):
    output_template = str(
        VIDEO_DIR / f"{video_number}.%(ext)s"
    )

    options = {
        "format": (
            "bestvideo[height<=1080]+bestaudio/"
            "best[height<=1080]"
        ),
        "outtmpl": output_template,
        "merge_output_format": "mp4",
        "noplaylist": True,
        "continuedl": True,
        "overwrites": False,
        "retries": 10,
        "fragment_retries": 10,
        "concurrent_fragment_downloads": 4,
        "windowsfilenames": True,
        "writeinfojson": False,
        "writedescription": False,
        "writesubtitles": False,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [
            lambda data: logging.info(
                "Download finished: %s",
                data.get("filename", "")
            )
            if data.get("status") == "finished"
            else None
        ]
    }

    logging.info(
        "Downloading video %s | ID: %s",
        video_number,
        video_id
    )

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)

    if not info:
        raise RuntimeError("No video information returned.")

    video_path = find_downloaded_file(video_number)

    if not video_path:
        raise FileNotFoundError(
            f"Downloaded file {video_number} could not be located."
        )

    append_metadata(
        info,
        video_number,
        video_id,
        url,
        video_path
    )

    update_archive(video_id)

    logging.info(
        "Successfully saved %s | %s",
        video_path.name,
        info.get("title", "Unknown title")
    )


def main():
    setup_directories()
    setup_logging()

    logging.info("Starting RoadEye downloader.")

    urls = load_urls()

    if not urls:
        logging.warning("No valid URLs found in urls.txt.")
        return

    existing_csv_ids = load_existing_csv_ids()
    archive_ids = load_archive_ids()

    next_number = get_next_video_number()
    downloaded_count = 0
    skipped_count = 0

    for url, video_id in urls:
        if video_id in existing_csv_ids:
            logging.info(
                "Already recorded in CSV. Skipping: %s",
                video_id
            )
            skipped_count += 1
            continue

        if video_id in archive_ids:
            logging.warning(
                "Already present in download archive but missing "
                "from CSV. Skipping: %s",
                video_id
            )
            skipped_count += 1
            continue

        try:
            download_video(
                url,
                video_id,
                next_number
            )

            existing_csv_ids.add(video_id)
            archive_ids.add(video_id)

            downloaded_count += 1
            next_number += 1

        except Exception:
            logging.exception(
                "Failed to download video: %s",
                video_id
            )

    logging.info("RoadEye download session completed.")
    logging.info("Successfully downloaded: %s", downloaded_count)
    logging.info("Skipped: %s", skipped_count)


if __name__ == "__main__":
    main()
