import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from torch.utils.tensorboard import SummaryWriter  # Added SummaryWriter
from datetime import datetime  # <-- ADD THIS LINE

# Import your custom modules
from config.config_manager import (
    load_config,
    get_kaggle_image_paths,
    get_gait_file_paths,
)
from models.fusion_net import MultiModalPDFusionNet
from train import PairedMultiModalDataset, setup_and_check


def evaluate_split(test_size):
    """Trains a model for a specific split matching train.py exactly and logs to TensorBoard."""
    split_train = int((1 - test_size) * 100)
    split_val = int(test_size * 100)
    split_name = f"{split_train}_{split_val}"

    print(f"\n========================================================")
    print(f"🚀 STARTING EXPERIMENT: SPLIT {split_train}:{split_val}")
    print(f"========================================================")

    config, img_paths, img_labels, gait_paths, gait_labels, device = setup_and_check()

    # 1. Split Data based on the provided test_size
    i_train_p, i_val_p, i_train_l, i_val_l = train_test_split(
        img_paths, img_labels, test_size=test_size, random_state=42, stratify=img_labels
    )
    g_train_p, g_val_p, g_train_l, g_val_l = train_test_split(
        gait_paths,
        gait_labels,
        test_size=test_size,
        random_state=42,
        stratify=gait_labels,
    )

    # 2. Setup Datasets
    train_dataset = PairedMultiModalDataset(
        i_train_p, i_train_l, g_train_p, g_train_l, is_validation=False
    )
    val_dataset = PairedMultiModalDataset(
        i_val_p, i_val_l, g_val_p, g_val_l, is_validation=True
    )

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    # 3. Initialize fresh Model & Optimizer
    model = MultiModalPDFusionNet().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-3)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Initialize TensorBoard Writer for this specific split
    writer = SummaryWriter(log_dir=f"runs/split_experiment_{split_name}_{timestamp}")

    epochs = 30
    best_val_loss = float("inf")
    patience = 10
    epochs_no_improve = 0

    best_val_acc_at_stop = 0.0
    best_train_acc_at_stop = 0.0

    for epoch in range(epochs):
        # TRAIN
        model.train()
        running_train_loss = 0.0
        correct_train, total_train = 0, 0
        for imgs, gaits, targets in train_loader:
            imgs, gaits, targets = imgs.to(device), gaits.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(imgs, gaits)
            loss = criterion(logits, targets.unsqueeze(1))
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item()
            predictions = (torch.sigmoid(logits) >= 0.5).float()
            correct_train += (predictions == targets.unsqueeze(1)).sum().item()
            total_train += targets.size(0)

        train_loss = running_train_loss / len(train_loader)
        train_acc = correct_train / total_train if total_train > 0 else 0

        # VALIDATION
        model.eval()
        val_loss = 0.0
        correct_val, total_val = 0, 0
        with torch.no_grad():
            for imgs, gaits, targets in val_loader:
                imgs, gaits, targets = (
                    imgs.to(device),
                    gaits.to(device),
                    targets.to(device),
                )
                logits = model(imgs, gaits)
                batch_loss = criterion(logits, targets.unsqueeze(1))
                val_loss += batch_loss.item()

                predictions = (torch.sigmoid(logits) >= 0.5).float()
                correct_val += (predictions == targets.unsqueeze(1)).sum().item()
                total_val += targets.size(0)

        val_loss = val_loss / len(val_loader)
        val_acc = correct_val / total_val if total_val > 0 else 0

        # Log to TensorBoard
        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Validation", val_loss, epoch)
        writer.add_scalar("Accuracy/Train", train_acc, epoch)
        writer.add_scalar("Accuracy/Validation", val_acc, epoch)

        print(
            f"   Epoch {epoch+1}/{epochs} - Val Loss: {val_loss:.4f} | Train Acc: {train_acc*100:.1f}% | Val Acc: {val_acc*100:.1f}%"
        )

        # Early Stopping Logic
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc_at_stop = val_acc
            best_train_acc_at_stop = train_acc
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"🛑 EARLY STOPPING TRIGGERED.")
                break

    writer.close()
    return best_train_acc_at_stop * 100, best_val_acc_at_stop * 100


def run_all_splits():
    splits = [0.20, 0.25, 0.30, 0.40, 0.50]
    labels = ["80:20", "75:25", "70:30", "60:40", "50:50"]

    train_accuracies = []
    val_accuracies = []

    for test_size in splits:
        t_acc, v_acc = evaluate_split(test_size)
        train_accuracies.append(t_acc)
        val_accuracies.append(v_acc)

    print("\n📊 Generating Variations Split Graph...")
    x = np.arange(len(labels))
    width = 0.35

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    rects1 = ax.bar(
        x - width / 2,
        train_accuracies,
        width,
        label="Training Accuracy",
        color="#1f77b4",
    )
    rects2 = ax.bar(
        x + width / 2,
        val_accuracies,
        width,
        label="Validation Accuracy",
        color="#ff7f0e",
    )

    ax.set_ylabel("Peak Accuracy (%)", fontsize=12)
    ax.set_xlabel("Train:Test Data Split Ratio", fontsize=12)
    ax.set_title(
        "Impact of Dataset Splitting Ratio on Model Performance",
        fontsize=15,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim([0, 110])
    ax.legend(loc="lower left")

    ax.bar_label(rects1, padding=3, fmt="%.1f%%")
    ax.bar_label(rects2, padding=3, fmt="%.1f%%")

    fig.tight_layout()
    plt.savefig("figure_8_split_variations.png", dpi=300)
    print("✅ Successfully generated 'figure_8_split_variations.png'")


if __name__ == "__main__":
    run_all_splits()
