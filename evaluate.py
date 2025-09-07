import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, roc_curve, auc

from utils.dataset_utils import DeepFakeDataset
from models.deepfakex_model import DeepFakeXModel
from utils.metrics import calculate_metrics

def plot_confusion_matrix(y_true, y_pred, classes, fold, output_dir):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(cmap="Blues", values_format='d')
    plt.title(f"Confusion Matrix - Fold {fold}")
    plt.savefig(os.path.join(output_dir, f"confusion_matrix_fold{fold}.png"))
    plt.close()

def plot_roc_curve(y_true, y_probs, fold, output_dir):
    fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1])  # Binary: class 1 as positive
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {roc_auc:.2f}")
    plt.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - Fold {fold}")
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(output_dir, f"roc_curve_fold{fold}.png"))
    plt.close()

def evaluate_all_folds():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sequence_len = 5
    batch_size = 8
    num_folds = 5

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    os.makedirs("results", exist_ok=True)
    summary = []

    for fold in range(1, num_folds + 1):
        print(f"\n=== Evaluating Fold {fold} ===")

        model_path = f"checkpoints/deepfakex_fold{fold}.pth"
        metadata_csv = f"data/metadata/val_meta_fold{fold}.csv"
        dataset = DeepFakeDataset(
            metadata_csv=metadata_csv,
            frame_root="data/frames",
            freq_root="data/frequency",
            sequence_len=sequence_len,
            transform=transform
        )
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

        model = DeepFakeXModel(sequence_len=sequence_len).to(device)
        model.load_state_dict(torch.load(model_path))
        model.eval()

        all_preds = []
        all_targets = []

        with torch.no_grad():
            for spatial, freq, label in dataloader:
                spatial, freq, label = spatial.to(device), freq.to(device), label.to(device)
                outputs = model(spatial, freq)
                probs = outputs.softmax(dim=1).cpu()
                all_preds.append(probs)
                all_targets.append(label.cpu())

        all_preds = torch.cat(all_preds).numpy()
        all_targets = torch.cat(all_targets).numpy()
        pred_labels = all_preds.argmax(axis=1)

        # Compute and save metrics
        metrics = calculate_metrics(all_targets, pred_labels, all_preds)
        print(metrics)
        summary.append({**metrics, "fold": fold})

        # Save visualizations
        plot_confusion_matrix(all_targets, pred_labels, classes=["Real", "Fake"], fold=fold, output_dir="results")
        plot_roc_curve(all_targets, all_preds, fold=fold, output_dir="results")

    # Save summary CSV
    df_summary = pd.DataFrame(summary)
    df_summary.to_csv("results/evaluation_summary.csv", index=False)
    print("\n✅ Evaluation summary saved to results/evaluation_summary.csv")

if __name__ == "__main__":
    evaluate_all_folds()
