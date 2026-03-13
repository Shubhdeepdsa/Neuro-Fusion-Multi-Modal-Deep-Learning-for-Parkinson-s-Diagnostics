import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from adjustText import adjust_text  # <-- ADD THIS NEW IMPORT


def generate_comparison_plots(csv_path):
    # 1. Load the data
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"❌ Error: {csv_path} not found. Run your benchmark script first!")
        return

    # IMPORTANT: Since standard models weren't trained on your data,
    # you should manually add the 'Accuracy (%)' column here based on your literature search.
    # (Values are placeholder examples and should be replaced with actual cited results)
    accuracy_map = {
        "AlexNet (Classic)": 82.1,
        "ResNet-50 (Standard)": 87.4,
        "DenseNet-121": 88.2,
        "Inception-v3": 89.5,
        "ViT-B/16 (Transformer)": 90.1,
        "MobileNet-V2 (Light)": 85.3,
        "Proposed FusionNet (Ours)": 93.3,  # Your actual result
    }

    df["Accuracy (%)"] = df["Model Architecture"].map(accuracy_map)

    # 2. Setup Plot Aesthetics
    sns.set_theme(style="whitegrid")
    metrics = ["Params (M)", "GFLOPs", "Inference (ms)", "Accuracy (%)"]

    # --- FIGURE 1: MULTI-PANEL BAR CHART ---
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()

    for i, metric in enumerate(metrics):
        # Sort by the current metric to make bars look organized
        temp_df = df.sort_values(metric, ascending=True)

        # Color our model differently to highlight it
        palette = [
            "royalblue" if "Ours" in m else "lightgrey"
            for m in temp_df["Model Architecture"]
        ]

        sns.barplot(
            x=metric, y="Model Architecture", data=temp_df, ax=axes[i], palette=palette
        )
        axes[i].set_title(f"Comparison: {metric}", fontsize=14, fontweight="bold")
        axes[i].set_ylabel("")
        axes[i].set_xlabel(metric, fontsize=12)

    plt.suptitle(
        "Multi-Modal FusionNet vs. Gold Standard Architectures",
        fontsize=18,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig("figure_10_multi_metric_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()  # Close figure to free memory
    print("✅ Saved Figure 10: Multi-metric bar charts.")

    # --- FIGURE 2: THE EFFICIENCY FRONTIER (Accuracy vs. Speed) - FIXED LABEL OVERLAP ---
    plt.figure(figsize=(10, 7))

    # Bubble size represents Model Size (Params)
    scatter = sns.scatterplot(
        data=df,
        x="Inference (ms)",
        y="Accuracy (%)",
        size="Params (M)",
        hue="Model Architecture",
        sizes=(100, 1000),
        alpha=0.7,
        palette="viridis",
    )

    # --- NEW: Automatically Adjust Text to Avoid Overlaps ---
    texts = []
    # Collect text objects for all points first, placing them basically
    for i in range(df.shape[0]):
        text = plt.text(
            df["Inference (ms)"][i],
            df["Accuracy (%)"][i],
            df["Model Architecture"][i],
            fontsize=9,
            fontweight="bold" if "Ours" in df["Model Architecture"][i] else "normal",
            ha="left",  # horizontal alignment
            va="bottom",  # vertical alignment
        )
        texts.append(text)

    # Call adjust_text to find collision-free positions iteratively.
    # It also draws a subtle grey connecting line for relocated labels.
    # You can tune 'arrowprops' and 'lim' (iteration limit) as needed.
    adjust_text(texts, arrowprops=dict(arrowstyle="-", color="grey", lw=1), lim=1000)

    plt.title("The Accuracy-Efficiency Frontier", fontsize=16, fontweight="bold")
    plt.xlabel("Inference Latency (ms) - Lower is Better", fontsize=12)
    plt.ylabel("Diagnostic Accuracy (%) - Higher is Better", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.0)

    plt.tight_layout()
    plt.savefig("figure_11_efficiency_frontier.png", dpi=300, bbox_inches="tight")
    plt.close()  # Close figure
    print("✅ Saved Figure 11: Accuracy vs. Latency scatter plot with adjusted labels.")


if __name__ == "__main__":
    generate_comparison_plots("comprehensive_comparison.csv")
