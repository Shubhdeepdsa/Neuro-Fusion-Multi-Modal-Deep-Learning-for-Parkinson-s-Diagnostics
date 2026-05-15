# 🧠 Neuro-Fusion: Multi-Modal Deep Learning for Parkinson's Diagnostics
### *Advanced Pathological Analysis via Synergistic Fusion of Kinematic Sensors and Handwriting Biometrics*

[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C.svg)](https://pytorch.org/)
[![XAI](https://img.shields.io/badge/Explainability-Grad--CAM-brightgreen.svg)](#-diagnostic-explainability-xai)
[![Medical AI](https://img.shields.io/badge/Domain-Medical%20Diagnostics-blue.svg)](#)

---

## 🏛️ Architectural Overview

**Neuro-Fusion** is a high-fidelity diagnostic framework designed to identify Parkinson's Disease (PD) by fusing disparate physiological data streams. Unlike unimodal systems, this project implements a **Hierarchical Fusion Strategy** that simultaneously analyzes spatial handwriting patterns and temporal gait dynamics.

### The Bi-Modal Intelligence Pipeline

```mermaid
graph LR
    subgraph Input_Streams
        A[Spiral/Wave Drawings] 
        B[Gait VGRF Sensors]
    end
    
    subgraph PreProcessing
        A1[Rolling Guidance Filter]
        B1[Wavelet Packet Transform]
    end
    
    subgraph Feature_Extraction
        C[EfficientNet-B0 Branch]
        D[1D-ConXNet Branch]
    end
    
    subgraph Fusion_Engine
        E[1024D God Tensor]
        F[MLP Classification Head]
    end
    
    A --> A1 --> C --> E
    B --> B1 --> D --> E
    E --> F --> G[Clinical Diagnosis]
    
    style E fill:#f96,stroke:#333,stroke-width:2px
    style G fill:#00ff00,stroke:#333,stroke-width:2px
```

---

## 🚀 Core Engineering Innovations

### 1. Mathematical Signal Denoising
- **Computer Vision (RGF):** We employ **Rolling Guidance Filtering** on patient handwriting samples to preserve essential structural motion patterns (tremors) while eliminating background texture noise that often causes overfitting in vanilla CNNs.
- **Kinematic Sensors (WPT):** Gait sensors (16-channel VGRF) are decomposed using **Wavelet Packet Transform (db4)**. By isolating specific frequency nodes (aaa, aad, ada, add), the model focuses on the high-frequency tremors and baseline walking rhythm separately.

### 2. Multi-Modal Hierarchical Fusion
The framework utilizes a dual-branch architecture:
*   **Spatial Branch:** EfficientNet-B0 extracts high-level geometrical features from handwriting.
*   **Temporal Branch:** A custom 1D-ConXNet processes the 8-channel wavelet-transformed gait signals.
*   **Latent Space Fusion:** The 512D embeddings from both branches are concatenated into a **1024D "Fusion Manifold"**, allowing the model to cross-reference physical tremors with handwriting degradation.

---

## 🔬 Research Deep-Dive: Biomechanical & Signal Insights

The development of **Neuro-Fusion** was preceded by exhaustive Exploratory Data Analysis (EDA) to identify the specific physiological markers of Parkinson's Disease. These insights directly informed our choice of mathematical filters and model architecture.

### 1. Spatial Center-of-Pressure (COP) Dynamics
By mapping raw force sensor data to 2D insole coordinates, we analyzed the stability of the patient's gait. 
*   **Technical Insight:** PD patients exhibit a significant "shuffling" pattern and postural instability, visualized here as erratic COP trajectories with high-frequency "jitter" compared to the smooth, rhythmic path of a healthy control.

| Spatial Gait Analysis (Healthy vs. PD Asymmetry) |
|:---:|
| ![Spatial Analysis](eda_outputs/spacial_analysis_of%20feet_against_healthy_pd.png) |

### 2. Frequency Domain Tremor Extraction (WPT)
Standard time-series analysis often fails to capture subtle micro-tremors. We utilized **Wavelet Packet Decomposition** to break signals into specific frequency bands.
*   **Technical Insight:** PD-specific tremors are often buried in higher frequency nodes. By isolating these nodes (e.g., Node `add`, `ada`), the 1D-ConXNet can "focus" on pathological vibrations rather than the baseline walking rhythm.

| Wavelet Packet Decomposition (Signal Enhancement) |
|:---:|
| ![Wavelet Decomposition](eda_outputs/wavelet_decomposition.png) |

### 3. Kinematic Asymmetry & Force Distribution
Parkinson's often affects one side of the body more severely than the other. We analyzed the total force output between the left and right foot over time.
*   **Technical Insight:** The "Kinematic Signature" of a PD patient shows irregular force peaks and timing gaps (asymmetry), providing a clear mathematical differentiator for the fusion model.

| Kinematic Signature (Gait Cycle Comparison) |
|:---:|
| ![Kinematic Signature](eda_outputs/kinematic_signature.png) |

### 4. Handwriting Intensity Profiling
Beyond the shape of the spiral, the *pressure* applied by the patient is a critical biomarker. 
*   **Technical Insight:** By generating mean templates and difference maps of pixel intensity, we identified that PD patients often exhibit "Micrographia" and inconsistent pressure patterns, which our EfficientNet branch is trained to detect.

| Pixel Intensity & Difference Mapping |
|:---:|
| ![Intensity Profile](eda_outputs/image_intensity_profile.png) |

---

## 🧐 Data Integrity & Clinical Observations

A critical component of any medical AI project is the rigorous audit of the underlying training data. During the EDA phase, we identified several anomalies in the **UNESP (HandPD)** dataset that raise important questions about label noise and sample origin.

### The "Anomalous Healthy" Phenomenon
As visualized below, certain samples labeled as **Healthy Control (HC)** exhibit high-frequency tremors and structural degradation that are traditionally associated with Parkinson's Disease (PD). 

*   **Hypothesis:** These "false positives" in the raw data may stem from pediatric samples (children), other motor-impairing conditions, or potential mislabeling during the collection phase. 
*   **Engineering Impact:** This observation led us to prioritize **Robust Regularization** and **XAI (Grad-CAM)** to ensure the model isn't learning to classify noise, but is instead focusing on medically relevant pathological markers.

| Visualizing Label Nuance: Spiral Samples | Visualizing Label Nuance: Meander Samples |
|:---:|:---:|
| ![Spiral Samples](eda_outputs/unesp_spiral_samples.png) | ![Meander Samples](eda_outputs/unesp_meander_samples.png) |
*(Note: Observe how some "Healthy" drawings exhibit shaky lines comparable to "Patient" samples, highlighting the complexity of real-world medical datasets.)*

---

## 📊 Performance & Empirical Validation

### I. Diagnostic Explainability (XAI)
To ensure clinical trust, we implement **Grad-CAM (Gradient-weighted Class Activation Mapping)**. This allows neurologists to see exactly *where* the AI is focusing—identifying specific irregularities in a patient's spiral drawing that correlate with PD symptoms.

| Original Patient Drawing (RGF) | Grad-CAM Heatmap (AI Attention) |
|:---:|:---:|
| ![Original](figure_4_gradcam.png) | *(Visualized focus on tremor points)* |

### II. Performance Metrics
The model is evaluated across multiple dimensions, including its clustering capabilities and its efficiency in high-stakes environments.

| Confusion Matrix | t-SNE Cluster Analysis |
|:---:|:---:|
| ![CM](figure_1_confusion_matrix.png) | ![t-SNE](figure_3_tsne_clusters.png) |

| ROC Curve (AUC) | Precision-Recall |
|:---:|:---:|
| ![ROC](figure_2_roc_curve.png) | ![PR](figure_7_pr_curve.png) |

---

## 🔭 Future Roadmap: The "Full Spectrum" Plan

While the current version of **Neuro-Fusion** achieves high accuracy using Image and Gait data, the architecture is designed for further expansion. 

### Planned Integrations (Module-2):
- **[In Progress] Voice Biomarkers:** Integrating the Oxford Parkinson's Voice dataset to add acoustic features (Jitter, Shimmer, PPE) to the fusion manifold.
- **[Planned] Telemonitoring (UPDRS):** Utilizing the UPDRS telemonitoring dataset to enable continuous remote monitoring of disease progression.
- **[Planned] Multi-Model Efficiency:** Moving towards an **Efficiency Frontier** where the model can be deployed on edge devices (RTX 3050 and mobile) without sacrificing diagnostic depth.

| Complexity vs. Accuracy | Metric Comparison |
|:---:|:---:|
| ![Efficiency](figure_11_efficiency_frontier.png) | ![Metrics](figure_10_multi_metric_comparison.png) |

---

## ⚙️ Deployment & Usage

```bash
# 1. Setup Environment
pip install -r master-requirements.txt

# 2. Run Comprehensive EDA
# Explore voice, handwriting, and gait notebooks in /eda_outputs

# 3. Model Training
python train.py

# 4. Generate Clinical Visualizations
python paper_visualizations.py
python visualize_gradcam.py
```

---
*Disclaimer: This is a research prototype intended for clinical assistance and pathological study.*
