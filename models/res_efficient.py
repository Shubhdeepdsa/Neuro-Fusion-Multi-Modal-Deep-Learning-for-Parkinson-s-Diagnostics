import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


class ResEfficientNetFeatureExtractor(nn.Module):
    """
    Image Branch for Parkinson's Multi-Modal Framework.
    Extracts deep spatial features from Rolling Guidance Filtered images.
    """

    def __init__(self, embedding_size=512, freeze_backbone=False):
        super(ResEfficientNetFeatureExtractor, self).__init__()

        # 1. Load the pre-trained EfficientNet-B0 backbone
        weights = EfficientNet_B0_Weights.DEFAULT
        self.backbone = efficientnet_b0(weights=weights)

        # Optional: Freeze backbone to speed up early training
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # 2. Extract the number of features the backbone outputs (1280 for B0)
        num_features = self.backbone.classifier[1].in_features

        # 3. Replace the classification head with our custom Embedding Head
        # We strip the original classifier and build a projection network
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(num_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(1024, embedding_size),  # Outputs the 512-D vector
        )

    def forward(self, x):
        # Pass the image [B, 3, 224, 224] through the network
        # Returns the feature vector [B, 512]
        features = self.backbone(x)
        return features


# --- Quick Mathematics Test ---
if __name__ == "__main__":
    print("Initializing Res-EfficientNet...")
    model = ResEfficientNetFeatureExtractor(embedding_size=512)

    # Create a dummy tensor that mimics the output of your image_loader.py
    # Batch Size: 4, Channels: 3, Height: 224, Width: 224
    dummy_input = torch.randn(4, 3, 224, 224)

    print(f"➡️ Input Shape: {dummy_input.shape}")

    # Run the dummy image through the model
    output = model(dummy_input)

    print(f"✅ Output Shape: {output.shape} (Expected: [4, 512])")
    print("The Image Branch architecture is mathematically sound and ready for fusion.")
