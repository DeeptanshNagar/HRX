import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
"""
PCA Analysis — Body Performance Dataset
=========================================
Dataset: https://www.kaggle.com/datasets/kukuroo3/body-performance-data
Performs Principal Component Analysis on 10 numeric features, visualises
results and saves all figures to the ./output/ folder.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA

# ── Configuration ──────────────────────────────────────────────────────────
DATA_PATH   = "bodyPerformance.csv"
OUTPUT_DIR  = "output"
RANDOM_SEED = 42
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 1. Load & Explore ─────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print("=" * 60)
print("BODY PERFORMANCE — PCA ANALYSIS")
print("=" * 60)
print(f"\nDataset shape : {df.shape}")
print(f"Columns       : {list(df.columns)}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nDescriptive statistics:\n{df.describe()}")
print(f"\nMissing values:\n{df.isnull().sum()}")

# ── 2. Preprocessing ──────────────────────────────────────────────────────
# Encode gender: M=1, F=0  (used only for colouring, NOT fed into PCA)
le_gender = LabelEncoder()
df["gender_enc"] = le_gender.fit_transform(df["gender"])

# Separate numeric features (exclude gender & class)
numeric_cols = [
    "age", "height_cm", "weight_kg", "body fat_%",
    "diastolic", "systolic", "gripForce",
    "sit and bend forward_cm", "sit-ups counts", "broad jump_cm",
]

X = df[numeric_cols].copy()
y = df["class"]  # target label (A/B/C/D)

# Check for missing values in numeric features
print(f"\nMissing values in numeric features: {X.isnull().sum().sum()}")

# ── 3. Standardisation ────────────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nFeatures standardised (mean=0, std=1).")

# ── 4. PCA ─────────────────────────────────────────────────────────────────
pca = PCA(random_state=RANDOM_SEED)
X_pca = pca.fit_transform(X_scaled)

explained = pca.explained_variance_ratio_
cumulative = np.cumsum(explained)

print("\n--- Explained Variance by Component ---")
for i, (ev, cv) in enumerate(zip(explained, cumulative), 1):
    bar = "#" * int(ev * 50)
    print(f"  PC{i:>2}  {ev:6.2%}  (cumulative {cv:6.2%})  {bar}")

# How many components for 95% variance?
n_95 = np.argmax(cumulative >= 0.95) + 1
print(f"\n-> {n_95} components explain >= 95% of variance.")

# ── 5. Component loadings table ────────────────────────────────────────────
loadings = pd.DataFrame(
    pca.components_.T,
    index=numeric_cols,
    columns=[f"PC{i}" for i in range(1, len(numeric_cols) + 1)],
)
print(f"\n--- PCA Loadings (Feature -> Component weights) ---\n{loadings.round(3)}")

# Save loadings to CSV
loadings.round(4).to_csv(os.path.join(OUTPUT_DIR, "pca_loadings.csv"))

# ── 6. Visualisations ─────────────────────────────────────────────────────
# Define a nice colour palette for classes A–D
class_palette = {"A": "#2ecc71", "B": "#3498db", "C": "#f39c12", "D": "#e74c3c"}
class_order   = ["A", "B", "C", "D"]

plt.rcParams.update({
    "figure.dpi": 150,
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titleweight": "bold",
})

# ────────────── 6a. Scree Plot ──────────────────────────────────────────────
fig, ax1 = plt.subplots(figsize=(10, 5))
x_ticks = np.arange(1, len(explained) + 1)

color1 = "#3498db"
color2 = "#e74c3c"

ax1.bar(x_ticks, explained * 100, color=color1, alpha=0.7, label="Individual")
ax1.set_xlabel("Principal Component")
ax1.set_ylabel("Explained Variance (%)", color=color1)
ax1.set_xticks(x_ticks)
ax1.set_xticklabels([f"PC{i}" for i in x_ticks], rotation=45)
ax1.tick_params(axis="y", labelcolor=color1)

ax2 = ax1.twinx()
ax2.plot(x_ticks, cumulative * 100, "o-", color=color2, linewidth=2, label="Cumulative")
ax2.axhline(95, ls="--", color="gray", alpha=0.6, label="95% threshold")
ax2.set_ylabel("Cumulative Variance (%)", color=color2)
ax2.tick_params(axis="y", labelcolor=color2)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")

plt.title("Scree Plot — Explained Variance per Principal Component")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_scree_plot.png"), bbox_inches="tight")
plt.close()
print("\n[OK] Saved 01_scree_plot.png")

# --- 6b. 2-D Scatter (PC1 vs PC2) by Class ---
fig, ax = plt.subplots(figsize=(10, 8))
for cls in class_order:
    mask = y == cls
    ax.scatter(
        X_pca[mask, 0], X_pca[mask, 1],
        c=class_palette[cls], label=f"Class {cls}",
        alpha=0.4, s=15, edgecolors="none",
    )
ax.set_xlabel(f"PC1 ({explained[0]:.1%} variance)")
ax.set_ylabel(f"PC2 ({explained[1]:.1%} variance)")
ax.set_title("PCA — 2D Projection (PC1 vs PC2) by Performance Class")
ax.legend(title="Class", markerscale=3)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_pca_2d_scatter.png"), bbox_inches="tight")
plt.close()
print("[OK] Saved 02_pca_2d_scatter.png")

# --- 6c. Biplot (PC1 vs PC2 + Loading arrows) ---
fig, ax = plt.subplots(figsize=(12, 9))

# Scatter (subsample for clarity)
rng = np.random.RandomState(RANDOM_SEED)
idx = rng.choice(len(X_pca), size=min(3000, len(X_pca)), replace=False)
for cls in class_order:
    mask = y.iloc[idx] == cls
    ax.scatter(
        X_pca[idx[mask], 0], X_pca[idx[mask], 1],
        c=class_palette[cls], label=f"Class {cls}",
        alpha=0.3, s=12, edgecolors="none",
    )

# Loading vectors
arrow_scale = 4
for i, feat in enumerate(numeric_cols):
    ax.annotate(
        "",
        xy=(pca.components_[0, i] * arrow_scale, pca.components_[1, i] * arrow_scale),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.8),
    )
    ax.text(
        pca.components_[0, i] * arrow_scale * 1.12,
        pca.components_[1, i] * arrow_scale * 1.12,
        feat, fontsize=9, fontweight="bold", color="black",
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.8),
    )

ax.set_xlabel(f"PC1 ({explained[0]:.1%} variance)")
ax.set_ylabel(f"PC2 ({explained[1]:.1%} variance)")
ax.set_title("Biplot — Feature Loadings on PC1 & PC2")
ax.legend(title="Class", markerscale=3, loc="upper left")
ax.grid(alpha=0.3)
ax.axhline(0, color="gray", lw=0.5)
ax.axvline(0, color="gray", lw=0.5)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_biplot.png"), bbox_inches="tight")
plt.close()
print("[OK] Saved 03_biplot.png")

# --- 6d. Loadings Heatmap ---
fig, ax = plt.subplots(figsize=(10, 7))
sns.heatmap(
    loadings.iloc[:, :6],  # first 6 PCs
    annot=True, fmt=".2f", cmap="RdBu_r", center=0,
    linewidths=0.5, ax=ax, cbar_kws={"label": "Loading weight"},
)
ax.set_title("Feature Loadings Heatmap (PC1–PC6)")
ax.set_ylabel("Original Feature")
ax.set_xlabel("Principal Component")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "04_loadings_heatmap.png"), bbox_inches="tight")
plt.close()
print("[OK] Saved 04_loadings_heatmap.png")

# --- 6e. 3-D Scatter (PC1, PC2, PC3) ---
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection="3d")
for cls in class_order:
    mask = y == cls
    ax.scatter(
        X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2],
        c=class_palette[cls], label=f"Class {cls}",
        alpha=0.3, s=8,
    )
ax.set_xlabel(f"PC1 ({explained[0]:.1%})")
ax.set_ylabel(f"PC2 ({explained[1]:.1%})")
ax.set_zlabel(f"PC3 ({explained[2]:.1%})")
ax.set_title("PCA — 3D Projection (PC1, PC2, PC3)")
ax.legend(title="Class", markerscale=3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "05_pca_3d_scatter.png"), bbox_inches="tight")
plt.close()
print("[OK] Saved 05_pca_3d_scatter.png")

# --- 6f. Pair plot of first 4 PCs ---
pc_df = pd.DataFrame(X_pca[:, :4], columns=["PC1", "PC2", "PC3", "PC4"])
pc_df["class"] = y.values

g = sns.pairplot(
    pc_df, hue="class", palette=class_palette,
    hue_order=class_order, plot_kws={"alpha": 0.3, "s": 8},
    diag_kind="kde",
)
g.figure.suptitle("Pair Plot — First 4 Principal Components", y=1.02, fontweight="bold")
g.savefig(os.path.join(OUTPUT_DIR, "06_pairplot_pc1_pc4.png"), bbox_inches="tight")
plt.close()
print("[OK] Saved 06_pairplot_pc1_pc4.png")

# --- 6g. Correlation matrix of original features ---
fig, ax = plt.subplots(figsize=(10, 8))
corr = df[numeric_cols].corr()
mask_tri = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(
    corr, mask=mask_tri, annot=True, fmt=".2f", cmap="coolwarm",
    center=0, linewidths=0.5, ax=ax, vmin=-1, vmax=1,
    cbar_kws={"label": "Pearson r"},
)
ax.set_title("Correlation Matrix — Original Numeric Features")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "07_correlation_matrix.png"), bbox_inches="tight")
plt.close()
print("[OK] Saved 07_correlation_matrix.png")

# ── 7. Summary ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"  * Total features analysed   : {len(numeric_cols)}")
print(f"  * Total samples             : {len(df)}")
print(f"  * PC1 explains              : {explained[0]:.2%}")
print(f"  * PC1 + PC2 explain         : {cumulative[1]:.2%}")
print(f"  * Components for 95% var.   : {n_95}")
print(f"  * All outputs saved to      : ./{OUTPUT_DIR}/")
print("=" * 60)
print("\nDone!")
