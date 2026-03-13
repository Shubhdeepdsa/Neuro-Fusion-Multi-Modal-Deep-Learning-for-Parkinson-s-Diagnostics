import torch
import torch.nn as nn

# Import the feature extractors we just built
from .res_efficient import ResEfficientNetFeatureExtractor
from .conxnet_1d import ConXNet1DFeatureExtractor


class MultiModalPDFusionNet(nn.Module):
    """
    Hierarchical Fusion Strategy for Module-1.
    Combines spatial features (Res-EfficientNet) and temporal features (1D-ConXNet).
    """

    def __init__(
        self, image_embedding_size=512, signal_embedding_size=512, dropout_rate=0.4
    ):
        super(MultiModalPDFusionNet, self).__init__()

        # 1. Initialize the dual branches
        self.image_branch = ResEfficientNetFeatureExtractor(
            embedding_size=image_embedding_size
        )
        self.signal_branch = ConXNet1DFeatureExtractor(
            in_channels=8, embedding_size=signal_embedding_size
        )

        # 2. Calculate the size of the concatenated vector (512 + 512 = 1024)
        fused_dim = image_embedding_size + signal_embedding_size

        # 3. The Classification Head
        # This acts as the "judge" that looks at both feature sets and makes a decision
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            # Final output layer: 1 neuron for Binary Classification (Healthy vs PD)
            nn.Linear(128, 1),
        )

    def forward(self, image_x, signal_x):
        # Pass inputs through their respective branches
        img_features = self.image_branch(image_x)  # Shape: [B, 512]
        sig_features = self.signal_branch(signal_x)  # Shape: [B, 512]

        # Concatenate the features along the channel dimension
        fused_features = torch.cat(
            (img_features, sig_features), dim=1
        )  # Shape: [B, 1024]

        # Pass the fused vector through the classification head
        logits = self.classifier(fused_features)  # Shape: [B, 1]

        return logits


# --- Quick Mathematics Test ---
if __name__ == "__main__":
    print("Initializing Multi-Modal Fusion Network...")
    model = MultiModalPDFusionNet()

    # 1. Create dummy image batch [Batch: 4, Channels: 3, H: 224, W: 224]
    dummy_images = torch.randn(4, 3, 224, 224)

    # 2. Create dummy signal batch [Batch: 4, Channels: 8, Seq_Len: 12000]
    dummy_signals = torch.randn(4, 8, 12000)

    print(f"➡️ Image Input Shape: {dummy_images.shape}")
    print(f"➡️ Signal Input Shape: {dummy_signals.shape}")

    # 3. Run the complete forward pass
    output_logits = model(dummy_images, dummy_signals)

    print(f"✅ Final Output Shape: {output_logits.shape} (Expected: [4, 1])")
    print("The complete Module-1 architecture is successfully stitched together!")
