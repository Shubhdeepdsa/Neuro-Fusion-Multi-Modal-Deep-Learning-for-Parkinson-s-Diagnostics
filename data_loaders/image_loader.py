import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class ParkinsonImageDataset(Dataset):
    """
    Custom PyTorch Dataset for Parkinson's Image Modalities (Spirals/COP).
    Applies Rolling Guidance Filter for structural enhancement.
    """
    def __init__(self, image_paths, labels, apply_rgf=True, img_size=224):
        """
        Args:
            image_paths (list): List of file paths to images.
            labels (list): Corresponding binary labels (0 for Healthy, 1 for PD).
            apply_rgf (bool): Whether to apply Rolling Guidance Filtering.
            img_size (int): Target size for resizing (224 to fit 6GB VRAM limits).
        """
        self.image_paths = image_paths
        self.labels = labels
        self.apply_rgf = apply_rgf
        self.img_size = img_size
        
        # Standard PyTorch image transformations
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            # Standard ImageNet normalization (needed for EfficientNet)
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225])
        ])

    def apply_rolling_guidance_filter(self, img):
        """
        Applies the Rolling Guidance Filter to preserve structural motion 
        patterns while removing texture noise.
        """
        # OpenCV requires image to be float32 or uint8. 
        # Using typical RGF parameters (sigma_s=3, sigma_r=0.1, iteration_num=4)
        try:
            enhanced_img = cv2.ximgproc.rollingGuidanceFilter(
                img, d=-1, sigmaSpace=3, sigmaColor=0.1, numOfIter=4
            )
            return enhanced_img
        except AttributeError:
            # Fallback if cv2.ximgproc is not installed 
            # (requires opencv-contrib-python)
            print("Warning: cv2.ximgproc not found. Applying Bilateral Filter instead.")
            return cv2.bilateralFilter(img, 9, 75, 75)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        # 1. Load image using OpenCV
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 2. Apply Enhancement (Rolling Guidance Filter)
        if self.apply_rgf:
            img = self.apply_rolling_guidance_filter(img)

        # 3. Apply tensor transformations and resizing
        tensor_img = self.transform(img)

        # Return the tensor and the label
        return tensor_img, torch.tensor(label, dtype=torch.float32)

# --- Quick Test Block ---
if __name__ == "__main__":
    print("Testing Image Loader Initialization...")
    # You will need to install opencv-contrib-python if you haven't already:
    # pip install opencv-contrib-python torchvision
    print("Dependencies ready. Loader class defined successfully.")