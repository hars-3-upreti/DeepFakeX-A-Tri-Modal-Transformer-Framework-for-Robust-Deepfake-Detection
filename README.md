# DeepFakeX-A-Tri-Modal-Transformer-Framework-for-Robust-Deepfake-Detection

## 📜 Overview
DeepFakeX is a **deepfake detection framework** that integrates **spatial, frequency, and temporal cues** using a **multi-stream transformer-based architecture**. Unlike conventional models that rely solely on RGB image features, DeepFakeX extracts **frequency-domain artifacts** using Discrete Cosine Transform (DCT) and **temporal dynamics** between video frames using transformers.  

This project was developed as part of coursework at **National Taiwan University (NTU)** and evaluated on the **Celeb-DF v2 dataset**, achieving **AUC up to 0.92** and **F1 score up to 0.95** using stratified 5-fold cross-validation.

---

## 🔥 Key Features
- **Tri-Modal Feature Learning**: Extracts and fuses spatial (RGB), frequency (DCT), and temporal information.  
- **Learnable Fusion Token**: Captures inter-frame and inter-modality attention in a unified transformer.  
- **Efficient Backbones**: Uses EfficientNet-B0 for RGB frames and lightweight CNNs for DCT features.  
- **Temporal Modeling**: Transformer encoder processes frame-level sequence embeddings.  
- **Class Imbalance Handling**: Focal Loss with metadata-driven undersampling.  
- **Reproducible & Modular Pipeline**: All steps (data processing, model training, evaluation) are modular and reproducible.  

---

## 📂 Project Structure
DeepFakeX/
├── data/ # Dataset folder (Celeb-DF v2)
├── models/ # Model architectures and transformers
├── scripts/ # Training, evaluation, preprocessing scripts
├── utils/ # Utility functions (metrics, dataloaders, etc.)
├── results/ # Logs, metrics, and trained weights
├── requirements.txt # Python dependencies
└── README.md # Project documentation

markdown
Copy code

---

## 📊 Dataset Details
We use the **[Celeb-DF v2](https://www.kaggle.com/datasets/reubensuju/celeb-df-v2)** dataset, one of the most realistic deepfake detection benchmarks:  
- **5,000+ videos** (real and fake) with **high-quality deepfakes**.  
- Generated with improved synthesis models, minimizing visual artifacts like flickering and boundary distortions.  
- Dataset includes **59 celebrity identities**.  
- **Frame Extraction**: We extract a fixed number of frames per video (T=5).  
- **Frequency Maps**: DCT applied to each grayscale frame for frequency-domain representation.  
- **Cross-Validation**: 5-fold stratified cross-validation for robust performance evaluation.  

---

## 🧠 Methodology

### Pipeline Overview
1. **Preprocessing**:  
   - Extract fixed-length frame sequences (T=5 frames per video).  
   - Compute **2D Discrete Cosine Transform (DCT)** on grayscale frames to generate frequency maps.  

2. **Spatial Encoder**:  
   - Uses **EfficientNet-B0** (pretrained on ImageNet) to encode RGB frames into embeddings.  

3. **Frequency Encoder**:  
   - Lightweight CNN extracts embeddings from DCT images.  

4. **Feature Fusion**:  
   - Spatial and frequency embeddings are concatenated and linearly projected to a unified embedding size.  

5. **Temporal Transformer**:  
   - Models sequential frame relationships using self-attention and positional encodings.  

6. **Fusion Transformer**:  
   - A **learnable fusion token** attends to all frame embeddings for joint spatiotemporal reasoning.  

7. **Classification Head**:  
   - A simple MLP classifier predicts binary labels (real/fake) from the fusion token.  

---

### Mathematical Notation
For each frame `t` in a sequence of `T` frames:  
1. Spatial feature: `f_spatial ∈ R^d`  
2. Frequency feature: `f_freq ∈ R^d`  
3. Concatenation and projection:  
F_fused = P · [f_spatial || f_freq] ∈ R^d

markdown
Copy code
4. Temporal modeling:  
F_temp = Transformer_temp(F_fused + E_pos)

javascript
Copy code
5. Fusion Transformer with token `z_fusion`:  
Z_in = [z_fusion; F_temp]
Z_out = Transformer_fusion(Z_in + E'_pos)

markdown
Copy code
6. Classification:  
y_hat = MLP(z'_fusion)

yaml
Copy code

---

## 📈 Results

| Fold | Accuracy | AUC   | F1 Score | Precision | Recall |
|------|----------|-------|----------|-----------|--------|
| 1    | 0.812    | 0.901 | 0.880    | 0.968     | 0.808  |
| 2    | 0.833    | 0.856 | 0.899    | 0.930     | 0.869  |
| 3    | 0.875    | 0.919 | 0.924    | 0.963     | 0.888  |
| 4    | 0.913    | 0.917 | 0.949    | 0.949     | 0.949  |
| 5    | 0.836    | 0.910 | 0.897    | 0.964     | 0.838  |

- **Max AUC:** 0.92  
- **Max F1 Score:** 0.95  
- **Key Insight:** Tri-modal fusion improves performance and stability across splits.

---
