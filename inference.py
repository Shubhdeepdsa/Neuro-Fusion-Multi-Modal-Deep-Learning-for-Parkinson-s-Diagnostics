import os
import torch
import torch.nn as nn
import random

# Import your custom modules
from data_loaders.image_loader import ParkinsonImageDataset
from data_loaders.gait_loader import ParkinsonGaitDataset
from config.config_manager import (
    load_config,
    get_kaggle_image_paths,
    get_gait_file_paths,
)
from models.fusion_net import MultiModalPDFusionNet


def load_trained_model(model_path, device):
    """Loads the architecture and injects your trained weights."""
    print(f"🧠 Loading trained model from {model_path}...")
    model = MultiModalPDFusionNet().to(device)

    # Load the weights into the architecture
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )

    # CRITICAL: Put the model in evaluation mode (turns off Dropout and BatchNorm updates)
    model.eval()
    return model


def predict_patient(model, image_path, gait_path, device):
    """Simulates a clinical diagnosis for a single patient."""
    print("\n--------------------------------------------------")
    print(f"🔬 ANALYZING NEW PATIENT DATA...")
    print(f"📷 Image: {os.path.basename(image_path)}")
    print(f"🚶 Gait: {os.path.basename(gait_path)}")

    # 1. Preprocess the raw files using your existing loaders
    # We pass a dummy label [0] because we don't know the answer yet!
    img_dataset = ParkinsonImageDataset([image_path], [0], apply_rgf=True)
    gait_dataset = ParkinsonGaitDataset([gait_path], [0], apply_wpt=True)

    img_tensor, _ = img_dataset[0]
    gait_tensor, _ = gait_dataset[0]

    # 2. Add a "Batch" dimension of 1 (PyTorch expects [Batch, Channels, ...])
    img_tensor = img_tensor.unsqueeze(0).to(device)
    gait_tensor = gait_tensor.unsqueeze(0).to(device)

    # 3. Perform the Inference
    with torch.no_grad():  # Tell PyTorch not to calculate gradients (saves memory)
        logits = model(img_tensor, gait_tensor)

        # Convert raw logits to a percentage probability using Sigmoid
        probability = torch.sigmoid(logits).item() * 100

    # 4. Interpret the Results
    print("\n📊 --- DIAGNOSTIC REPORT ---")
    if probability >= 50.0:
        print(f"⚠️ Diagnosis: PARKINSON'S DISEASE DETECTED")
        print(f"🎯 Confidence: {probability:.2f}%")
    else:
        print(f"✅ Diagnosis: HEALTHY CONTROL")
        # Invert the probability for healthy confidence (e.g., 20% PD = 80% Healthy)
        healthy_confidence = 100.0 - probability
        print(f"🎯 Confidence: {healthy_confidence:.2f}%")
    print("--------------------------------------------------\n")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load the Model
    model_path = "best_parkinsons_fusion_model.pth"
    if not os.path.exists(model_path):
        print("❌ Error: Could not find 'best_parkinsons_fusion_model.pth'.")
        exit()

    model = load_trained_model(model_path, device)

    # 2. Grab some sample data to test
    config = load_config("config.yaml")
    img_paths, img_labels = get_kaggle_image_paths(config)
    gait_paths, gait_labels = get_gait_file_paths(config)

    # Let's test a known Healthy Patient (Label 0)
    healthy_imgs = [p for p, l in zip(img_paths, img_labels) if l == 0]
    healthy_gaits = [p for p, l in zip(gait_paths, gait_labels) if l == 0]
    predict_patient(
        model, random.choice(healthy_imgs), random.choice(healthy_gaits), device
    )

    # Let's test a known Parkinson's Patient (Label 1)
    pd_imgs = [p for p, l in zip(img_paths, img_labels) if l == 1]
    pd_gaits = [p for p, l in zip(gait_paths, gait_labels) if l == 1]
    predict_patient(model, random.choice(pd_imgs), random.choice(pd_gaits), device)
