import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

# Import your custom modules
from train import PairedMultiModalDataset, setup_and_check
from models.fusion_net import MultiModalPDFusionNet


def generate_tsne():
    config, img_paths, img_labels, gait_paths, gait_labels, device = setup_and_check()

    # Grab the validation data (using your locked seeds)
    _, i_val_p, _, i_val_l = train_test_split(
        img_paths, img_labels, test_size=0.2, random_state=42, stratify=img_labels
    )
    _, g_val_p, _, g_val_l = train_test_split(
        gait_paths, gait_labels, test_size=0.2, random_state=42, stratify=gait_labels
    )

    val_dataset = PairedMultiModalDataset(
        i_val_p, i_val_l, g_val_p, g_val_l, is_validation=True
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    # Load Model
    model = MultiModalPDFusionNet().to(device)
    model.load_state_dict(
        torch.load(
            "best_parkinsons_fusion_model.pth", map_location=device, weights_only=True
        )
    )
    model.eval()

    extracted_features = []
    labels = []

    # 1. We use a PyTorch "Forward Hook" to secretly grab the data from the fusion layer
    def get_features_hook(module, input, output):
        # output is the 1024-D concatenated tensor
        extracted_features.append(output.detach().cpu().numpy())

    # Attach the hook right after the features are fused, before the classifier
    # In fusion_net.py, we concatenate then pass to self.classifier.
    # Let's hook the first layer of the classifier.
    hook_handle = model.classifier[0].register_forward_hook(get_features_hook)

    print("🧠 Extracting 1024-D high-level features from the Validation Set...")
    with torch.no_grad():
        for imgs, gaits, targets in val_loader:
            imgs, gaits = imgs.to(device), gaits.to(device)
            _ = model(imgs, gaits)  # This triggers the hook
            labels.append(targets.item())

    hook_handle.remove()

    # Format the data for t-SNE
    features_array = np.concatenate(extracted_features, axis=0)  # Shape: [15, 1024]
    labels_array = np.array(labels)

    # 2. Apply t-SNE Dimensionality Reduction
    print("📉 Compressing 1024 dimensions down to 2D using t-SNE...")
    # perplexity is low because validation set is small (15)
    tsne = TSNE(n_components=2, perplexity=5, random_state=42, max_iter=1000)
    tsne_results = tsne.fit_transform(features_array)

    # 3. Plotting
    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        x=tsne_results[:, 0],
        y=tsne_results[:, 1],
        hue=["Parkinson's" if l == 1 else "Healthy" for l in labels_array],
        palette=["#FF5722", "#4CAF50"],  # Deep orange and green
        s=150,
        alpha=0.9,
        edgecolor="black",
    )
    plt.title(
        "t-SNE Projection of Fused Multi-Modal Features", fontsize=16, fontweight="bold"
    )
    plt.xlabel("t-SNE Dimension 1", fontsize=12)
    plt.ylabel("t-SNE Dimension 2", fontsize=12)
    plt.legend(title="True Clinical Label", title_fontsize="13", fontsize="12")
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.savefig("figure_3_tsne_clusters.png", dpi=300, bbox_inches="tight")
    print("✅ High-res t-SNE plot saved as 'figure_3_tsne_clusters.png'.")


if __name__ == "__main__":
    generate_tsne()
