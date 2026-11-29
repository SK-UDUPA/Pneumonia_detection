# 🩺 Pneumonia Detection from Chest X-Rays

An end-to-end medical deep learning solution for detecting **Pneumonia** from chest X-ray radiographs using **Custom Convolutional Neural Networks (CNN)** and **Transfer Learning (MobileNetV2 / ResNet50)** in PyTorch.

Features an interactive **Streamlit Web Application** for real-time diagnostic inference.

---

## 🌟 Key Features
- **Custom CNN Architecture**: Multi-layer CNN with Batch Normalization, Spatial Dropout, and Global Average Pooling to mitigate overfitting.
- **Transfer Learning**: Fine-tuned MobileNetV2 / ResNet50 pre-trained on ImageNet.
- **Interactive Web UI**: Streamlit interface (`app.py`) for uploading X-ray images and obtaining probability score breakdowns.
- **1-Click Launcher**: Double-click `run_ui.bat` on Windows to start the web app instantly.
- **Explainable AI Ready**: Modular hooks for Grad-CAM activation visualization of lung opacities.

---

## 📂 Repository Structure
```text
pneumonia_detection/
├── app.py                # Streamlit Web App Interface
├── run_ui.bat            # 1-Click Batch launcher for Web App
├── data/                 # Dataset directory (Kaggle API)
├── models/               # Saved model weights (.pth)
├── outputs/              # Evaluation plots & confusion matrix
├── src/
│   ├── download_data.py  # Automated Kaggle dataset downloader
│   ├── model.py          # Custom CNN & MobileNetV2 Transfer Learning
│   ├── train.py          # Data augmentation & model training pipeline
│   └── evaluate.py       # Metrics, test evaluation & confusion matrix
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
```

---

## 🚀 Quick Start Guide

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
Ensure your Kaggle API key (`kaggle.json`) is placed in `~/.kaggle/` or set `$env:KAGGLE_USERNAME` and `$env:KAGGLE_KEY`.
```bash
python src/download_data.py
```

### 3. Model Training
Train the Transfer Learning model:
```bash
python src/train.py
```

### 4. Evaluation
Evaluate the model on the test dataset:
```bash
python src/evaluate.py
```

### 5. Launch Interactive UI
Double-click `run_ui.bat` or run:
```bash
streamlit run app.py
```
