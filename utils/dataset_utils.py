import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np
import cv2
from glob import glob
from pathlib import Path
import pandas as pd
import torch.nn.functional as F


class DeepFakeDataset(Dataset):
    def __init__(self, metadata_csv, frame_root, freq_root, sequence_len=5, transform=None, freq_transform=None):
        self.metadata = pd.read_csv(metadata_csv)
        self.frame_root = frame_root
        self.freq_root = freq_root
        self.sequence_len = sequence_len
        self.transform = transform
        self.freq_transform = freq_transform

        self.samples = []
        for _, row in self.metadata.iterrows():
            label = row["label"]
            video_folder = Path(row["folder_path"])
            frame_paths = sorted(list(video_folder.glob("*.jpg")))

            if len(frame_paths) < sequence_len:
                continue

            # Create sliding windows
            for i in range(len(frame_paths) - sequence_len + 1):
                frame_seq = frame_paths[i:i + sequence_len]
                self.samples.append((frame_seq, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        frame_seq, label = self.samples[idx]

        spatial_seq = []
        freq_seq = []

        for frame_path in frame_seq:
            # Load image
            img = cv2.imread(str(frame_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            if self.transform:
                img = self.transform(img)
            else:
                img = torch.tensor(img / 255.0, dtype=torch.float).permute(2, 0, 1)

            # Load frequency map
            freq_path = Path(self.freq_root) / frame_path.parts[-3] / frame_path.parts[-2] / (frame_path.stem + ".npy")
            freq = np.load(freq_path)
            freq = torch.from_numpy(freq).float().unsqueeze(0)  # (1, H, W)
            freq = F.interpolate(freq.unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=False).squeeze(0)


            spatial_seq.append(img)
            freq_seq.append(freq)

        spatial_seq = torch.stack(spatial_seq)  # (T, 3, H, W)
        freq_seq = torch.stack(freq_seq)        # (T, 1, H, W)

        return spatial_seq, freq_seq, torch.tensor(label, dtype=torch.long)
