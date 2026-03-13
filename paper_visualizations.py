import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    classification_report,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

# Import your custom modules
from data_loaders.image_loader import ParkinsonImageDataset
from data_loaders.gait_loader import ParkinsonGaitDataset
from config.config_manager import (
    load_config,
    get_kaggle_image_paths,
    get_gait_file_paths,
)
from models.fusion_net import MultiModalPDFusionNet
from train import PairedMultiModalDataset, setup_and_check  # Re-use the exact setup


def evaluate_and_plot():
    # 1. Setup and load the exact same Validation Set
    config, img_paths, img_labels, gait_paths, gait_labels, device = setup_and_check()

    # Use the same seed to guarantee the same 15 patients
    _, i_val_p, _, i_val_l = train_test_split(
        img_paths, img_labels, test_size=0.2, random_state=42, stratify=img_labels
    )
    _, g_val_p, _, g_val_l = train_test_split(
        gait_paths, gait_labels, test_size=0.2, random_state=42, stratify=gait_labels
    )

    val_dataset = PairedMultiModalDataset(
        i_val_p, i_val_l, g_val_p, g_val_l, is_validation=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False
    )  # Batch 1 for precise metric tracking

    # 2. Load the Best Model
    model_path = "best_parkinsons_fusion_model.pth"
    model = MultiModalPDFusionNet().to(device)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )
    model.eval()

    # 3. Gather Predictions
    all_targets = []
    all_probabilities = []
    all_predictions = []

    print("\n📊 Running inference on the Validation Set...")
    with torch.no_grad():
        for imgs, gaits, targets in val_loader:
            imgs, gaits = imgs.to(device), gaits.to(device)
            logits = model(imgs, gaits)

            prob = torch.sigmoid(logits).item()
            pred = 1.0 if prob >= 0.5 else 0.0

            all_probabilities.append(prob)
            all_predictions.append(pred)
            all_targets.append(targets.item())

    # --- VISUALIZATION 1: CONFUSION MATRIX ---
    print("Generating Confusion Matrix...")
    cm = confusion_matrix(all_targets, all_predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Healthy (0)", "Parkinson's (1)"],
        yticklabels=["Healthy (0)", "Parkinson's (1)"],
        annot_kws={"size": 16},
    )
    plt.title("Module-1: Multi-Modal Fusion Confusion Matrix", fontsize=14)
    plt.ylabel("True Clinical Diagnosis", fontsize=12)
    plt.xlabel("AI Predicted Diagnosis", fontsize=12)
    plt.tight_layout()
    plt.savefig(
        "figure_1_confusion_matrix.png", dpi=300
    )  # Saves a high-res image for the paper

    # --- VISUALIZATION 2: ROC CURVE ---
    print("Generating ROC Curve...")
    fpr, tpr, thresholds = roc_curve(all_targets, all_probabilities)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(
        fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})"
    )
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("Receiver Operating Characteristic (ROC)", fontsize=14)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("figure_2_roc_curve.png", dpi=300)
    # --- VISUALIZATION 3: PRECISION-RECALL CURVE ---
    print("Generating Precision-Recall Curve...")
    precision, recall, _ = precision_recall_curve(all_targets, all_probabilities)
    ap_score = average_precision_score(all_targets, all_probabilities)

    plt.figure(figsize=(8, 6))
    plt.plot(
        recall, precision, color="purple", lw=2, label=f"PR curve (AP = {ap_score:.3f})"
    )
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall (Sensitivity)", fontsize=12)
    plt.ylabel("Precision (Positive Predictive Value)", fontsize=12)
    plt.title("Precision-Recall Curve", fontsize=14)
    plt.legend(loc="lower left", fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("figure_7_pr_curve.png", dpi=300)
    # --- TERMINAL REPORT ---
    print("\n==================================================")
    print("📋 CLINICAL CLASSIFICATION REPORT")
    print("==================================================")
    print(
        classification_report(
            all_targets, all_predictions, target_names=["Healthy", "Parkinson's"]
        )
    )
    print(f"ROC AUC Score: {roc_auc:.4f}")
    print("==================================================")
    print(
        "\n✅ High-resolution figures saved as 'figure_1_confusion_matrix.png' and 'figure_2_roc_curve.png'."
    )


if __name__ == "__main__":
    evaluate_and_plot()
