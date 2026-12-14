<div align="center">

# 🧠 Brain Tumor Segmentation with Transformers

**Attention-augmented U-Net and TransUNet models for brain tumor segmentation on multimodal MRI (BraTS 2021).**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![TorchIO](https://img.shields.io/badge/TorchIO-0D1117?style=for-the-badge)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-BraTS%202021-F59E0B?style=for-the-badge)

</div>

---

## 📌 Overview

This repository explores **hybrid CNN–Transformer architectures** for segmenting gliomas in multimodal brain MRI.
The models combine a **U-Net encoder–decoder**, **Transformer blocks** for long-range context and **CBAM**
(Convolutional Block Attention Module — channel + spatial attention) to focus on the tumor regions.

Both **2D (slice-wise)** and **3D (volumetric)** variants are implemented, together with tools to visualize
MRI volumes and predictions in 2D and interactive 3D.

## 🏗️ Architectures

| Model | Dimension | Input modalities | Script |
|:--|:--:|:--|:--|
| CBAM U-Net | 2D | FLAIR · T1 · T1ce · T2 | `model_t1_t1ce_flair_t2.py` |
| CBAM U-Net (reduced input) | 2D | T1ce · T2 | `model_t1ce_t2_5.py` |
| CBAM-TransUNet | 2D | multimodal slices | `cbamunet2d.py`, `CBAM.py` |
| CBAM-TransUNet | 3D | multimodal volumes | `Cbam_transUNet.py`, `cbamtransunet_feb9.py` |
| TransUNet training loop | 3D | multimodal volumes | `TrainTrans.py` |

```mermaid
flowchart LR
    I[MRI volume<br/>FLAIR · T1 · T1ce · T2] --> E[CNN encoder<br/>+ CBAM]
    E --> T[Transformer<br/>bottleneck]
    T --> D[CNN decoder<br/>+ skip connections]
    D --> S[Segmentation<br/>mask]
```

## 📏 Evaluation

Models are evaluated with the standard segmentation metrics:

- **Dice score**
- **IoU / Jaccard index**
- **Precision** and **F1-score** (via `torchmetrics`)

## 📂 Repository structure

```text
visualisation_&&_2d_3d/
├── CBAM.py                    # CBAM block + 2D CBAM-TransUNet, Dice / IoU
├── Cbam_transUNet.py          # 3D CBAM-TransUNet
├── cbamtransunet_feb9.py      # 3D CBAM-TransUNet with TorchIO augmentation (128³ volumes)
├── cbamunet2d.py              # 2D CBAM-TransUNet on slices
├── model_t1_t1ce_flair_t2.py  # CBAM U-Net, 4 modalities
├── model_t1ce_t2_5.py         # CBAM U-Net, T1ce + T2
├── TrainTrans.py              # training script
├── test.py                    # inference / prediction
├── image2d3d.py               # 2D slices and 3D views of a patient
└── visualisation_3d.html      # interactive 3D visualization (Plotly)
```

## 🚀 Getting started

### 1. Requirements

```bash
pip install torch torchvision torchio torchmetrics nibabel numpy matplotlib plotly
```

### 2. Data

Download the **BraTS 2021 Task 1** training data and keep the original layout
(`BraTS2021_XXXXX/BraTS2021_XXXXX_{flair,t1,t1ce,t2,seg}.nii.gz`).

Then set `BRATS_PATH` (or `data_dir`) at the top of the script you want to run to your local dataset folder.

### 3. Train / visualize

```bash
cd "visualisation_&&_2d_3d"
python cbamunet2d.py        # 2D model
python Cbam_transUNet.py    # 3D model
python image2d3d.py         # visualize a patient in 2D / 3D
```

Open `visualisation_3d.html` in a browser for the interactive 3D view.

> 💡 3D models are memory-hungry: a GPU with ≥ 12 GB is recommended, with `batch_size=1`.

## 🔭 Roadmap

- [ ] Report per-region Dice (WT / TC / ET) in a single results table
- [ ] Centralize configuration (paths, hyper-parameters) in one file
- [ ] Add pretrained weights and an inference notebook

## 👤 Author

**Shakib YOUSSEF** — AI Research Engineer
[![GitHub](https://img.shields.io/badge/GitHub-shakib--svg-181717?style=flat-square&logo=github)](https://github.com/shakib-svg)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-ShakibYoussef-0A66C2?style=flat-square&logo=linkedin)](https://www.linkedin.com/in/ShakibYoussef)
