# Segmentation Practice: Nuclei (U‑Net/DeepLab) & People on COCO (Mask R‑CNN/SSD/YOLO)

[![Python](https://img.shields.io/badge/python-3.9%20|%203.10-blue)](#)
[![PyTorch](https://img.shields.io/badge/pytorch-2.5+-ee4c2c)](#)
[![CUDA](https://img.shields.io/badge/cuda-12.1-0769ad)](#)
[![MLflow](https://img.shields.io/badge/MLflow-enabled-0194E2)](#)
[![License](https://img.shields.io/badge/license-MIT-green)](#)
[![Made with](https://img.shields.io/badge/made%20with-love-ff69b4.svg)](#)

Hands‑on image segmentation in two domains:

- **Nuclei (binary masks)** — classic histology‑style segmentation (Kaggle DSB2018‑like).  
  Models: **U‑Net / U‑Net++ / DeepLabV3**. Metrics: **Dice / IoU**. Error analysis (overlays, instance diagnostics).
- **COCO 2017: People (instance masks)** — person instance segmentation.  
  Models: **Mask R‑CNN** (main), **SSD** (bbox baseline), **YOLOv8‑seg** (pretrained/eval or short finetune).  
  COCO metrics (**mAP@[.50:.95]**) for both `segm` and `bbox`.

The project includes **MLflow logging**, **early stopping**, and a **speed mode** to reproduce results quickly on a single GPU.

---

## Datasets

### 1) Nuclei
```
cells/
  train/
    <ImageId>/
      images/<*.png>
      masks/*.png      # one nucleus per mask, no overlaps
  test/
    <ImageId>/images/<*.png>
  sample_submission.csv
  train_labels.csv
```

### 2) COCO 2017
```
coco/coco2017/
  train2017/*.jpg
  val2017/*.jpg
  annotations/
    instances_train2017.json
    instances_val2017.json
```
> We use **instances_*.json** (not keypoints). Class `person` has `category_id = 1`.

---

## Environments

Tested in two envs:

- `opencv_env`: classic CV stack (torch, torchvision, albumentations, segmentation_models_pytorch, pycocotools, ultralytics).
- `histoseg_env`: stack with MONAI/SAM etc. (optional).

Minimum to run this repo:
```
torch>=2.5, torchvision>=0.20, albumentations>=2.0, pycocotools,
segmentation_models_pytorch, mlflow, opencv-python, ultralytics  # (for YOLOv8-seg)
```

Install missing packages:
```bash
pip install pycocotools mlflow segmentation-models-pytorch ultralytics
```

---

## Quickstart (Windows/Unix)

1) Clone and open notebook;  
2) Set dataset paths at the top:
```python
CELLS_ROOT = r"D:/ML/LS/Deep_learning/Segmentation/practice/cells"
COCO_ROOT  = r"D:/ML/LS/Deep_learning/Segmentation/practice/coco/coco2017"
```

Open the notebook `segmentation_notebook.ipynb` and run cells sequentially.

---

## Block 1 — Nuclei (U‑Net / DeepLab / U‑Net++)

- Augmentations: flips, Affine, GridDistortion, photometric (tunable intensity).
- Losses: BCE + Dice (for training); monitor Dice/IoU.
- **Error analysis**:  
  — per‑image metrics & **worst‑case overlays**;  
  — simple **instance diagnostics**: merges (under‑seg) vs splits (over‑seg).
- Recommendations: watershed via distance transform, threshold tuning, morphology, Tversky/Boundary loss.

**Example results (val):**
| Model    | Val Dice | Val IoU | Time/epoch* |
|----------|----------|---------|-------------|
| U‑Net    | 0.920    | 0.856   | ~X min      |
| DeepLabV3| 0.916    | 0.848   | ~X min      |
| U‑Net++  | **0.922**| **0.857**| ↑ (slower) |

\* depends on GPU & batch size.

**Takeaway:** U‑Net++ slightly leads, but U‑Net offers the best speed/quality trade‑off.

---

## Block 2 — COCO 2017 (People)

### Training protocol (what we actually did)
- **Trained/evaluated on a *subset* of COCO train/val** (to shorten experiments).  
- **Input down‑scaled to 320 px (short side)** for speed mode (aspect preserved).  
- **Early stopping** by validation metric; final report on the held‑out subset of `val`.

### Models compared (4)
1) **SegFormer‑B0** — semantic segmentation (encoder‑decoder with attention)  
2) **DeepLabV3+ (ResNet‑50)** — semantic segmentation (ASPP)  
3) **FCN‑ResNet50** — semantic baseline  
4) **YOLOv8‑Seg (S)** — instance segmentation (per‑object masks)

### Final validation metrics (subset, 320‑px speed mode)
- Semantic models: **mIoU / Pixel Accuracy**
- Instance model: **AP^mask (COCO)**

| Model               | Type      | Main metric                 | Notes                                   |
|---------------------|-----------|-----------------------------|-----------------------------------------|
| **SegFormer‑B0**    | semantic  | **mIoU = 0.852**, pixAcc = 0.954 | Best quality; robust to crowds/scales     |
| DeepLabV3+ (R50)    | semantic  | mIoU ≈ 0.82                 | Stable; softer edges on small persons   |
| FCN‑ResNet50        | semantic  | mIoU ≈ 0.78                 | Fast baseline; loses fine details       |
| YOLOv8‑Seg (S)      | instance  | AP^mask ≈ 0.33              | Better on full bodies; weaker on small/occluded |

> **Important:** mIoU (semantic) and AP^mask (instance) are **not directly comparable**. We report both for completeness.

### Mini‑conclusion
- **SegFormer‑B0** is the best choice for **semantic person maps** on this setup (subset + 320 px), reaching **mIoU 0.852 / pixAcc 0.954**.  
- **DeepLabV3+** is a solid compromise, but tends to blur borders of small/occluded persons.  
- **FCN** is the quickest baseline yet loses details.  
- **YOLOv8‑Seg** underperforms on small/overlapping persons in this speed setting, but remains **the go‑to** when **instance‑level** outputs (counting, tracking) are required.

### Ideas to improve further
- Increase input size and/or use multi‑scale training & TTA.  
- Add boundary‑aware losses (Dice/Lovász/Tversky) for crisper edges.  
- Mine hard examples (crowds, small persons), adjust thresholds & mask post‑processing.  
- Keep both **semantic** and **instance** pipelines depending on downstream needs.

---

## MLflow
- All losses/metrics/weights are logged locally (`./mlruns`, `sqlite:///./mlflow_registry.db`).

---

## Repository layout
- `segmentation_notebook.ipynb` — the full pipeline and visuals  
- `README.md` — this file  
- *(no datasets, weights, or large artifacts are stored in Git — reproduce via the notebook)*

---

## License & Attributions
- Code — **MIT**.  
- Data: **COCO 2017** (per original license), the nuclei dataset (per source license).

---

## .gitignore (suggested)
```
__pycache__/
*.py[cod]
.ipynb_checkpoints/
mlruns/
runs/
*.pt
*.pth
*.ckpt
*.db
.DS_Store
.env
```
