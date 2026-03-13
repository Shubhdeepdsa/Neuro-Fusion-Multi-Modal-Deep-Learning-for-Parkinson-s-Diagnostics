import torch
import torch.nn as nn
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# Import custom modules
from train import setup_and_check, PairedMultiModalDataset
from models.fusion_net import MultiModalPDFusionNet
from sklearn.model_selection import train_test_split


class ImageOnlyWrapper(nn.Module):
    """
    Tricks the Grad-CAM library into thinking this is an image-only model
    by hardcoding the patient's gait data into the forward pass.
    """

    def __init__(self, full_model, fixed_gait):
        super(ImageOnlyWrapper, self).__init__()
        self.full_model = full_model
        self.fixed_gait = fixed_gait

    def forward(self, image_x):
        return self.full_model(image_x, self.fixed_gait)


def generate_gradcam():
    config, img_paths, img_labels, gait_paths, gait_labels, device = setup_and_check()

    # Grab validation set
    _, i_val_p, _, i_val_l = train_test_split(
        img_paths, img_labels, test_size=0.2, random_state=42, stratify=img_labels
    )
    _, g_val_p, _, g_val_l = train_test_split(
        gait_paths, gait_labels, test_size=0.2, random_state=42, stratify=gait_labels
    )

    val_dataset = PairedMultiModalDataset(
        i_val_p, i_val_l, g_val_p, g_val_l, is_validation=True
    )

    # Let's grab the first Parkinson's patient in the validation set
    patient_idx = next(
        i for i, label in enumerate(val_dataset.static_pairs) if label[2] == 1
    )
    img_tensor, gait_tensor, target = val_dataset[patient_idx]

    img_tensor = img_tensor.unsqueeze(0).to(device)
    gait_tensor = gait_tensor.unsqueeze(0).to(device)

    # Load Model
    model = MultiModalPDFusionNet().to(device)
    model.load_state_dict(
        torch.load(
            "best_parkinsons_fusion_model.pth", map_location=device, weights_only=True
        )
    )
    model.eval()

    # Wrap the model for Grad-CAM
    wrapped_model = ImageOnlyWrapper(model, gait_tensor)

    # Target the final convolutional layer of the EfficientNet-B0 backbone
    # In EfficientNet, features[-1] is the final Conv2d layer before pooling
    target_layers = [model.image_branch.backbone.features[-1]]

    print("🔥 Generating Class Activation Map (Grad-CAM)...")
    cam = GradCAM(model=wrapped_model, target_layers=target_layers)

    # Create the heatmap
    # We pass target_category=None to get the heatmap for the highest predicted class
    grayscale_cam = cam(input_tensor=img_tensor, targets=None)[0, :]

    # Convert PyTorch tensor back to a normal image for visualization
    # PyTorch normalization needs to be reversed
    img_unnorm = img_tensor[0].cpu().numpy().transpose(1, 2, 0)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_unnorm = std * img_unnorm + mean
    img_unnorm = np.clip(img_unnorm, 0, 1)

    # Overlay heatmap on the drawing
    visualization = show_cam_on_image(img_unnorm, grayscale_cam, use_rgb=True)

    # Plotting
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(img_unnorm)
    axes[0].set_title("Original Patient Spiral (RGF Applied)", fontsize=14)
    axes[0].axis("off")

    axes[1].imshow(visualization)
    axes[1].set_title("Grad-CAM Heatmap (AI Attention)", fontsize=14)
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig("figure_4_gradcam.png", dpi=300, bbox_inches="tight")
    print("✅ High-res Grad-CAM plot saved as 'figure_4_gradcam.png'.")


if __name__ == "__main__":
    generate_gradcam()
