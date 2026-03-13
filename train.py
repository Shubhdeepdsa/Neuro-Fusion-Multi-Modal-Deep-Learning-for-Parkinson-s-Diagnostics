import os
import sys
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.model_selection import train_test_split
from tqdm import tqdm  # For nice progress bars
import numpy as np
from datetime import datetime  # <-- ADD THIS LINE

# Import your custom modules
from data_loaders.image_loader import ParkinsonImageDataset
from data_loaders.gait_loader import ParkinsonGaitDataset
from config.config_manager import (
    load_config,
    get_kaggle_image_paths,
    get_gait_file_paths,
)
from models.fusion_net import MultiModalPDFusionNet


# ==========================================
# 1. THE PAIRED DATASET (Solving the Label Match Problem)
# ==========================================
class PairedMultiModalDataset(Dataset):
    def __init__(
        self,
        img_paths,
        img_labels,
        gait_paths,
        gait_labels,
        apply_rgf=True,
        apply_wpt=True,
        max_length=12000,
        is_validation=False,
    ):
        self.healthy_imgs = [p for p, l in zip(img_paths, img_labels) if l == 0]
        self.pd_imgs = [p for p, l in zip(img_paths, img_labels) if l == 1]

        self.healthy_gaits = [p for p, l in zip(gait_paths, gait_labels) if l == 0]
        self.pd_gaits = [p for p, l in zip(gait_paths, gait_labels) if l == 1]

        self.num_healthy = min(len(self.healthy_imgs), len(self.healthy_gaits))
        self.num_pd = min(len(self.pd_imgs), len(self.pd_gaits))
        self.total_samples = self.num_healthy + self.num_pd

        self.img_loader = ParkinsonImageDataset([], [], apply_rgf=apply_rgf)
        self.gait_loader = ParkinsonGaitDataset(
            [], [], apply_wpt=apply_wpt, max_length=max_length
        )

        self.is_validation = is_validation

        # FIX: If this is the validation set, pre-generate STATIC pairs
        if self.is_validation:
            self.static_pairs = []
            for i in range(self.total_samples):
                if i < self.num_healthy:
                    self.static_pairs.append(
                        (
                            random.choice(self.healthy_imgs),
                            random.choice(self.healthy_gaits),
                            0,
                        )
                    )
                else:
                    self.static_pairs.append(
                        (random.choice(self.pd_imgs), random.choice(self.pd_gaits), 1)
                    )

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        if self.is_validation:
            # FIX: Always use the exact same pairs for validation
            img_path, gait_path, label = self.static_pairs[idx]
        else:
            # Training stays dynamic to help prevent overfitting
            if idx < self.num_healthy:
                label = 0
                img_path = random.choice(self.healthy_imgs)
                gait_path = random.choice(self.healthy_gaits)
            else:
                label = 1
                img_path = random.choice(self.pd_imgs)
                gait_path = random.choice(self.pd_gaits)

        self.img_loader.image_paths = [img_path]
        self.img_loader.labels = [label]
        self.gait_loader.file_paths = [gait_path]
        self.gait_loader.labels = [label]

        img_tensor, _ = self.img_loader[0]
        gait_tensor, target = self.gait_loader[0]

        return img_tensor, gait_tensor, target


# ==========================================
# 2. FAIL-FIRST SANITY CHECKS & SETUP
# ==========================================
def setup_and_check():
    print("--- RUNNING FAIL-FIRST CHECKS ---")

    # 1. Hardware Check (Targeting your RTX 3050)
    if not torch.cuda.is_available():
        print(
            "[ERROR] FATAL: CUDA is not available. Training on CPU will take weeks. Check PyTorch installation."
        )
        sys.exit()
    device = torch.device("cuda")
    print(f"[OK] GPU Detected: {torch.cuda.get_device_name(0)} (VRAM managed for 6GB)")

    # 2. Data Load Check
    config = load_config("config.yaml")
    img_paths, img_labels = get_kaggle_image_paths(config)
    gait_paths, gait_labels = get_gait_file_paths(config)

    if not img_paths or not gait_paths:
        print("[ERROR] FATAL: One of the datasets is empty. Check your YAML paths.")
        sys.exit()
    print("[OK] Data configurations loaded successfully.")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    return config, img_paths, img_labels, gait_paths, gait_labels, device


# ==========================================
# 3. THE TRAINING ENGINE
# ==========================================
def train_model():
    config, img_paths, img_labels, gait_paths, gait_labels, device = setup_and_check()

    # --- Data Splitting (80% Train, 20% Validation) ---
    print("\n--- CREATING TRAIN/VAL SPLITS ---")
    i_train_p, i_val_p, i_train_l, i_val_l = train_test_split(
        img_paths, img_labels, test_size=0.2, random_state=42, stratify=img_labels
    )
    g_train_p, g_val_p, g_train_l, g_val_l = train_test_split(
        gait_paths, gait_labels, test_size=0.2, random_state=42, stratify=gait_labels
    )
    # 1. Update the Dataset Initializations (pass is_validation=True)
    train_dataset = PairedMultiModalDataset(
        i_train_p, i_train_l, g_train_p, g_train_l, is_validation=False
    )
    val_dataset = PairedMultiModalDataset(
        i_val_p, i_val_l, g_val_p, g_val_l, is_validation=True
    )
    # Batch size 8 is safe for 6GB VRAM with EfficientNet-B0 + 1D-ConXNet
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    print(f"[OK] Train Pairs: {len(train_dataset)} | Val Pairs: {len(val_dataset)}")

    # --- Model, Loss, Optimizer ---
    model = MultiModalPDFusionNet().to(device)
    criterion = (
        nn.BCEWithLogitsLoss()
    )  # Perfect for binary classification without Sigmoid
    optimizer = optim.Adam(
        model.parameters(), lr=0.0001, weight_decay=1e-3
    )  # Increased weight decay for regularization
    # ... existing code ...
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(log_dir=f"runs/module_1_experiment_{timestamp}")
    epochs = 30  # We can safely increase this now because Early Stopping will catch it

    # --- NEW: Early Stopping Setup ---
    best_val_loss = float("inf")
    patience = 10  # INCREASED from 5 to 10 to give the model time to warm up
    epochs_no_improve = 0

    print("\n🚀 STARTING TRAINING LOOP...")
    for epoch in range(epochs):
        # ... your existing training phase ...
        # ... your existing validation phase ...
        # -- TRAINING PHASE --
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        loop = tqdm(train_loader, leave=False, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for imgs, gaits, targets in loop:
            # Move to GPU
            imgs, gaits, targets = imgs.to(device), gaits.to(device), targets.to(device)
            targets = targets.unsqueeze(1)  # Reshape for BCE Loss [Batch, 1]

            optimizer.zero_grad()

            # Forward Pass
            logits = model(imgs, gaits)
            loss = criterion(logits, targets)

            # Backward Pass
            loss.backward()
            optimizer.step()

            # Metrics
            running_loss += loss.item()
            predictions = (torch.sigmoid(logits) >= 0.5).float()
            correct_train += (predictions == targets).sum().item()
            total_train += targets.size(0)

            loop.set_postfix(loss=loss.item())

        train_loss = running_loss / len(train_loader)
        train_acc = correct_train / total_train

        # -- VALIDATION PHASE --
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for imgs, gaits, targets in val_loader:
                imgs, gaits, targets = (
                    imgs.to(device),
                    gaits.to(device),
                    targets.to(device),
                )
                targets = targets.unsqueeze(1)

                logits = model(imgs, gaits)
                loss = criterion(logits, targets)

                val_loss += loss.item()
                predictions = (torch.sigmoid(logits) >= 0.5).float()
                correct_val += (predictions == targets).sum().item()
                total_val += targets.size(0)

        val_loss = val_loss / len(val_loader)
        val_acc = correct_val / total_val

        # -- LOGGING TO TENSORBOARD --
        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Validation", val_loss, epoch)
        writer.add_scalar("Accuracy/Train", train_acc, epoch)
        writer.add_scalar("Accuracy/Validation", val_acc, epoch)
        print(
            f"Epoch [{epoch+1}/{epochs}] | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )
        # --- NEW: Early Stopping & Model Saving Logic ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            # Overwrite the file only when the model actually improves
            torch.save(model.state_dict(), "best_parkinsons_fusion_model.pth")
            print(
                f"   🌟 New best model saved! (Val Loss dropped to {best_val_loss:.4f})"
            )
        else:
            epochs_no_improve += 1
            print(f"   ⚠️ No improvement in Val Loss for {epochs_no_improve} epoch(s).")

            if epochs_no_improve >= patience:
                print(f"\n🛑 EARLY STOPPING TRIGGERED at Epoch {epoch+1}.")
                print(
                    f"The best model was saved with a Validation Loss of {best_val_loss:.4f}."
                )
                break  # Exits the training loop

    print("[OK] Training Complete. Model saved to 'parkinsons_fusion_model.pth'.")
    writer.close()


if __name__ == "__main__":
    # Ensure scikit-learn and tensorboard are installed before running
    train_model()
