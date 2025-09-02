# Medical X-ray Classification with Explainability (Grad-CAM)

End-to-end project for **Pneumonia vs Normal** classification using **ResNet-50** with **Grad-CAM** explainability and a **Streamlit** demo.  
Designed to run locally on the **Kaggle Chest X-ray Pneumonia** dataset (~1 GB).  
Structure also supports scaling to **NIH ChestX-ray14** (~40 GB) later.

**Tech Stack:** Python, PyTorch, ResNet50, Grad-CAM, Streamlit, NumPy, Pandas, Matplotlib

## 🚀 Quick Start

### 1) Create environment & install deps

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2) Get data (small: Kaggle Pneumonia)

Option A (recommended): **Kaggle API** (fast, script does it for you):

```bash
# Put your Kaggle API token at: ~/.kaggle/kaggle.json
python scripts/download_kaggle_pneumonia.py --out data
```

This creates `data/chest_xray/` with `train/`, `val/`, `test/` folders.

Option B: **Manual download**

- Download from Kaggle: "Chest X-Ray Images (Pneumonia)" by Paul Mooney
- Unzip so you get: `data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}`

### 3) Train (quick baseline)

```bash
python src/train.py   --dataset kaggle_pneumonia   --data_dir data/chest_xray   --arch resnet50   --epochs 3   --batch_size 16   --lr 3e-4   --out_dir models
```

This saves `models/kaggle_resnet50_best.pth` and a `metrics.json`.

### 4) Evaluate

```bash
python src/evaluate.py   --dataset kaggle_pneumonia   --data_dir data/chest_xray   --arch resnet50   --ckpt models/kaggle_resnet50_best.pth
```

### 5) Run Streamlit demo

```bash
streamlit run streamlit_app.py
```

- Upload a chest X-ray image (.png/.jpg)
- Pick your checkpoint file (defaults to `models/kaggle_resnet50_best.pth` if found)
- See prediction + Grad-CAM heatmap

---

## 📦 Project Structure

```
medical-xray-classification/
│── data/                 # dataset (download script puts files here)
│── models/               # saved models + pretrained weights
│── src/
│   ├── train.py          # training script
│   ├── evaluate.py       # evaluation script
│   ├── gradcam.py        # Grad-CAM explainability
│   ├── dataset.py        # PyTorch datasets & transforms
│   ├── model.py          # ResNet / ViT builders
│── scripts/
│   ├── download_kaggle_pneumonia.py
│   ├── prepare_nih14_README.txt
│── streamlit_app.py      # interactive demo with explainability
│── requirements.txt
│── README.md
```

## 🧠 NIH ChestX-ray14 (optional, large ~40GB)

This repo includes scaffolding to support NIH14 later. See `scripts/prepare_nih14_README.txt` for pointers.  
For resume: you can say “**Prototyped on Kaggle Pneumonia; scalable to NIH ChestX-ray14 (112k images)**”.

## 📑 Notes

- Mixed precision training enabled if CUDA is available.
- Grad-CAM targets the last conv stage automatically for ResNet; for ViT it uses attention rollout (requires `timm`).

## 🛡️ Disclaimer

This is an educational project. **Do not** use it for clinical decisions.
