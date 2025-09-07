import torch
from torch.utils.data import DataLoader
from torch import nn, optim
from sklearn.model_selection import StratifiedKFold
import numpy as np
import os
import pandas as pd
from collections import Counter

from utils.dataset_utils import DeepFakeDataset
from utils.train_utils import train_one_epoch, validate_one_epoch
from utils.metrics import calculate_metrics
from models.deepfakex_model import DeepFakeXModel
from torchvision import transforms

# ----------------------------
# Set reproducibility
torch.manual_seed(42)
np.random.seed(42)

# ----------------------------
# Define FocalLoss class
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.ce = nn.CrossEntropyLoss(reduction='none')

    def forward(self, input, target):
        ce_loss = self.ce(input, target)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# ----------------------------
# Data Balancing Utility
def balance_metadata(df):
    min_count = df['label'].value_counts().min()
    balanced_df = df.groupby('label').apply(lambda x: x.sample(min_count, random_state=42)).reset_index(drop=True)
    return balanced_df

# ----------------------------
# Main Training Loop
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = 13
    batch_size = 8
    lr = 1e-4
    sequence_len = 5

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    metadata = pd.read_csv("data/metadata/frames_metadata.csv")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (train_idx, val_idx) in enumerate(skf.split(metadata, metadata['label'])):
        print(f"\n=== Fold {fold+1} ===")

        train_meta = metadata.iloc[train_idx].reset_index(drop=True)
        val_meta = metadata.iloc[val_idx].reset_index(drop=True)

        # Log original class distribution
        print(f"[Before Balancing] Train class distribution: {Counter(train_meta['label'])}")
        print(f"[Before Balancing] Val class distribution:   {Counter(val_meta['label'])}")

        # Balance the training set
        train_meta = balance_metadata(train_meta)

        # Log new class distribution
        print(f"[After Balancing]  Train class distribution: {Counter(train_meta['label'])}")

        # Save fold-specific CSVs
        os.makedirs("data/metadata", exist_ok=True)
        train_csv_path = f"data/metadata/train_meta_fold{fold+1}.csv"
        val_csv_path = f"data/metadata/val_meta_fold{fold+1}.csv"
        train_meta.to_csv(train_csv_path, index=False)
        val_meta.to_csv(val_csv_path, index=False)

        train_dataset = DeepFakeDataset(
            metadata_csv=train_csv_path,
            frame_root="data/frames",
            freq_root="data/frequency",
            sequence_len=sequence_len,
            transform=transform
        )
        val_dataset = DeepFakeDataset(
            metadata_csv=val_csv_path,
            frame_root="data/frames",
            freq_root="data/frequency",
            sequence_len=sequence_len,
            transform=transform
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

        model = DeepFakeXModel(sequence_len=sequence_len).to(device)
        criterion = FocalLoss(alpha=1, gamma=2)
        optimizer = optim.Adam(model.parameters(), lr=lr)

        scaler = torch.amp.GradScaler() if torch.cuda.is_available() else None

        best_auc = 0
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            train_loss, train_preds, train_targets = train_one_epoch(
                model, train_loader, optimizer, criterion, device, scaler)
            val_loss, val_preds, val_targets = validate_one_epoch(
                model, val_loader, criterion, device)

            train_metrics = calculate_metrics(
                train_targets, train_preds.argmax(dim=1), train_preds.numpy())
            val_metrics = calculate_metrics(
                val_targets, val_preds.argmax(dim=1), val_preds.numpy())

            print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            print(f"Train Metrics: {train_metrics}")
            print(f"Val Metrics:   {val_metrics}")

            if val_metrics['auc'] > best_auc:
                best_auc = val_metrics['auc']
                os.makedirs("checkpoints", exist_ok=True)
                model_path = f"checkpoints/deepfakex_fold{fold+1}.pth"
                torch.save(model.state_dict(), model_path)
                print(f"✅ Saved Best Model: {model_path}")

if __name__ == "__main__":
    main()
