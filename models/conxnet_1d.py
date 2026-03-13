import torch
import torch.nn as nn


class ConXNet1DFeatureExtractor(nn.Module):
    """
    Signal Branch for Parkinson's Multi-Modal Framework.
    Extracts deep temporal features from Wavelet-enhanced 1D sequences.
    """

    def __init__(self, in_channels=8, embedding_size=512):
        super(ConXNet1DFeatureExtractor, self).__init__()

        # --- 1. Convolutional Feature Extractor ---
        # Input shape expected: [Batch, Channels (8), Sequence (12000)]
        self.features = nn.Sequential(
            # Block 1
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=32,
                kernel_size=7,
                stride=2,
                padding=3,
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4, stride=4),  # Aggressive downsampling
            # Block 2
            nn.Conv1d(
                in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4, stride=4),
            # Block 3
            nn.Conv1d(
                in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4, stride=4),
            # Block 4
            nn.Conv1d(
                in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1
            ),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),  # Forces the temporal dimension to exactly 1
        )

        # --- 2. Custom Embedding Head ---
        # Maps the 256 feature maps into your target 512-D vector
        self.embedding = nn.Sequential(
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(512, embedding_size),  # Outputs the final 512-D vector
        )

    def forward(self, x):
        # x shape: [B, 8, 12000]
        x = self.features(x)

        # x shape is now [B, 256, 1]. We need to flatten it to [B, 256] for the Linear layers.
        x = torch.flatten(x, 1)

        # x shape becomes [B, 512]
        x = self.embedding(x)
        return x


# --- Quick Mathematics Test ---
if __name__ == "__main__":
    print("Initializing 1D-ConXNet...")
    model = ConXNet1DFeatureExtractor(in_channels=8, embedding_size=512)

    # Create a dummy tensor mimicking the output of test_gait_loader.py
    # Batch Size: 4, Channels: 8, Sequence Length: 12000
    dummy_input = torch.randn(4, 8, 12000)

    print(f"➡️ Input Shape: {dummy_input.shape}")

    # Run the dummy signal through the model
    output = model(dummy_input)

    print(f"✅ Output Shape: {output.shape} (Expected: [4, 512])")
    print(
        "The Signal Branch architecture is mathematically sound and ready for fusion."
    )
