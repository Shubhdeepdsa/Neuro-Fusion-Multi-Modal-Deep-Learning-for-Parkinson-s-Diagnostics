import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Load the csv we just made
df = pd.read_csv("comparison_table.csv")

# Sort by params to make the chart look professional
df = df.sort_values("Params (M)", ascending=False)

plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Use a different color for your model to make it stand out
colors = ["grey" if "Ours" not in m else "royalblue" for m in df["Model"]]

ax = sns.barplot(x="Params (M)", y="Model", data=df, palette=colors)

plt.title(
    "Computational Complexity Comparison (Model Size)", fontsize=15, fontweight="bold"
)
plt.xlabel("Number of Parameters (Millions)", fontsize=12)
plt.ylabel("")  # Hide y-axis label for cleaner look

# Add values on the bars
for i, v in enumerate(df["Params (M)"]):
    ax.text(v + 1, i, f"{v}M", color="black", va="center", fontweight="bold")

plt.tight_layout()
plt.savefig("figure_9_complexity_comparison.png", dpi=300)
