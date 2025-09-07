import os
import cv2
import csv
from pathlib import Path
from tqdm import tqdm

def extract_frames_from_video(video_path, output_dir, fps_interval=1):
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(fps * fps_interval)

    frame_count = 0
    saved_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            frame_filename = f"frame_{saved_count:04d}.jpg"
            cv2.imwrite(os.path.join(output_dir, frame_filename), frame)
            saved_count += 1

        frame_count += 1

    cap.release()


def extract_all_videos(input_root, output_root, label_map, fps_interval=1, metadata_csv="data/metadata/frames_metadata.csv"):
    os.makedirs(output_root, exist_ok=True)
    os.makedirs(os.path.dirname(metadata_csv), exist_ok=True)

    metadata = []

    for category, label in label_map.items():
        video_dir = os.path.join(input_root, category)
        video_list = sorted(Path(video_dir).glob("*.mp4"))

        for video_path in tqdm(video_list, desc=f"Processing {category}"):
            video_id = video_path.stem
            subfolder = os.path.join(output_root, "real" if label == 0 else "fake", video_id)
            extract_frames_from_video(video_path, subfolder, fps_interval=fps_interval)

            metadata.append([video_id, subfolder, label])

    with open(metadata_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video_id", "folder_path", "label"])
        writer.writerows(metadata)

    print(f"Metadata CSV saved to {metadata_csv}")
