import os
import numpy as np
import cv2
from tqdm import tqdm
from pathlib import Path

def compute_dct(image):
    """Convert image to grayscale and compute DCT."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dct = cv2.dct(np.float32(gray) / 255.0)
    return dct

def compute_fft(image):
    """Convert image to grayscale and compute FFT magnitude spectrum."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-8)
    return magnitude_spectrum

def process_all_frames_to_freq(frame_root, freq_root, method='dct'):
    assert method in ['dct', 'fft'], "method must be 'dct' or 'fft'"
    os.makedirs(freq_root, exist_ok=True)

    real_videos = sorted(Path(frame_root, "real").glob("*"))
    fake_videos = sorted(Path(frame_root, "fake").glob("*"))
    all_videos = [("real", v) for v in real_videos] + [("fake", v) for v in fake_videos]

    for label, video_folder in tqdm(all_videos, desc=f"Processing {method.upper()} frequency features"):
        video_id = video_folder.name
        out_dir = Path(freq_root) / label / video_id
        out_dir.mkdir(parents=True, exist_ok=True)

        for frame_path in sorted(video_folder.glob("*.jpg")):
            img = cv2.imread(str(frame_path))

            if method == 'dct':
                freq_map = compute_dct(img)
            else:
                freq_map = compute_fft(img)

            # Normalize and save as .npy
            freq_map = (freq_map - freq_map.min()) / (freq_map.max() - freq_map.min() + 1e-8)
            out_path = out_dir / (frame_path.stem + ".npy")
            np.save(out_path, freq_map)
