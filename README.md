# Football Resolution Detection

**Does fine-tuning across multiple source resolutions improve football object detection at unseen resolutions?**

Final project for Deep Learning for Computer Vision (COMS 4995), Columbia University. 

Author: Markos Bontozoglou - UNI: mb5644

## Overview

This project investigates the robustness of football player and ball detection to reductions in source image resolution. Three YOLO11s detectors are compared using SoccerNet-Tracking 2023:

- **Baseline:** COCO-pretrained YOLO11s, without football-specific fine-tuning.
- **Standard:** YOLO11s fine-tuned on original 1080p football frames.
- **Mixed:** YOLO11s fine-tuned on the same frames, distributed across 1080p, 720p, 480p and 240p.

Both fine-tuned models use identical initial pretrained weights, underlying training frames and training settings. Lower-resolution images are downsampled using area interpolation and upsampled to their original dimensions using bilinear interpolation. All models are evaluated at four unseen source resolutions (900p, 540p, 360p and 144p) using class-specific AP@50 and AP@50–95.

Mixed-resolution fine-tuning improved 15 of 16 class-specific comparisons against standard fine-tuning. The largest gain was in ball AP@50 at 144p (approximately 15.86% to 27.51%).

## Repository and environment

The experiment is implemented in `FinalProjectReport.ipynb`. This is a research notebook, not a standalone application. Reproducing the project means recreating the datasets, fine-tuning the models, and running the evaluation and visualisation cells.

The original experiments used Google Colab with an NVIDIA Tesla T4 GPU, Python 3.13.16, PyTorch 2.14.1+cu130 and Ultralytics 8.4.230. A CUDA-enabled GPU is recommended for training and evaluation. Colab's preinstalled PyTorch and torchvision should be kept compatible with its CUDA runtime.

Main dependencies: SoccerNet, Ultralytics, PyTorch, torchvision, OpenCV, pandas, Matplotlib, PyYAML, tqdm, TorchMetrics and pycocotools. The notebook installs several of these packages itself. If a package is missing, install it in a Colab cell:

```python
%pip install SoccerNet ultralytics==8.4.230 torchmetrics pycocotools opencv-python pandas matplotlib pyyaml tqdm
```

## Reproducing the experiments

### 1. Set up Colab and storage

1. Download `FinalProjectReport.ipynb` from this repository and open it in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU** (or another compatible GPU).
3. Run the environment setup and Drive mounting cells. Create the project directory in your own Google Drive; the notebook uses the following paths by default:

```python
from google.colab import drive
from pathlib import Path

drive.mount('/content/drive')
project_dir = Path('/content/drive/MyDrive/YOLO_Final_Project')
for folder in ['raw_data', 'processed_data', 'training_runs', 'results']:
    (project_dir / folder).mkdir(parents=True, exist_ok=True)
```

If using a different project directory, update **all** hard-coded Drive paths in the notebook, not just `PROJECT_DIR`. Ensure that sufficient Drive and temporary Colab disk space are available for the raw and processed datasets.

### 2. Download SoccerNet-Tracking

The original dataset is not included in this repository. Obtain the 2023 tracking dataset from [SoccerNet](https://www.soccer-net.org/data) using its [official tracking instructions](https://github.com/SoccerNet/sn-tracking). Follow the dataset access and usage terms.

The notebook's dataset acquisition section uses the SoccerNet Python downloader:

```python
from SoccerNet.Downloader import SoccerNetDownloader

myDownloader = SoccerNetDownloader(
    LocalDirectory='/content/drive/MyDrive/YOLO_Final_Project/raw_data'
)
myDownloader.downloadDataTask(task='tracking-2023', split=['train', 'test'])
```

The original workflow expects `train.zip` and `test.zip` in `raw_data/tracking-2023/`. If the current downloader returns another directory layout, adjust the notebook's copy/extraction cells accordingly. The preprocessing code expects extracted sequence directories under `/content/SoccerNet/train` and `/content/SoccerNet/test`, including images, `seqinfo.ini`, `gameinfo.ini` and `gt/gt.txt`.

### 3. Generate the experimental datasets

**Important:** The download, extraction, preprocessing and archive-creation cells in the notebook are intentionally commented out (using triple-quoted strings or `#!` shell commands), because the original experiments reused datasets saved in Drive. For a fresh reproduction, remove the enclosing triple quotes and uncomment the relevant shell commands in these sections. Run them in order before attempting to load the cached ZIP files.

The preprocessing workflow:

1. Read the sequence and match metadata; use match IDs 6 and 9 for training, match ID 4 for validation, and the official labelled test split for testing. Run the overlap check to confirm match-level separation.
2. Sample every 25th frame, starting at frame 1 (approximately one frame per second).
3. Keep outfield players and goalkeepers as class `0` (player), and the ball as class `1`. Exclude referees and other classes. Clip bounding boxes to image boundaries, discard invalid boxes and convert annotations to YOLO format.
4. Generate the standard dataset with 1,170 training frames, 540 validation frames and 1,470 test frames.
5. Generate the mixed dataset by sorting and shuffling training filenames with seed 42, then assigning resolutions in round-robin order. Each training frame appears once: 293 at 1080p, 293 at 720p, 292 at 480p and 292 at 240p. Both training variants use the same original-resolution validation frames.
6. Generate four evaluation datasets at 900p, 540p, 360p and 144p from the same 1,470 held-out frames.
7. Run the archive creation and copy cells to save the three processed ZIPs in Drive.

Expected Drive layout after preprocessing:

```text
YOLO_Final_Project/
├── raw_data/
│   └── tracking-2023/
│       ├── train.zip
│       └── test.zip
├── processed_data/
│   ├── standard_dataset.zip
│   ├── mixed_dataset.zip
│   └── evaluation_datasets.zip
├── training_runs/
└── results/
```

If the three processed archives already exist in your Drive, skip raw dataset generation and reuse the notebook's ZIP loading/extraction cells. The archives are extracted to `/content/yolo_dataset`, `/content/mixed_dataset` and `/content/evaluation_datasets`.

### 4. Fine-tune the models

Run **YOLO Setup**, **Extracting the datasets**, and the dataset YAML creation cell. Verify that a GPU is available and that both YAML files point to the extracted datasets.

Run **Model fine-tuning** to train the standard and mixed detectors. Both use:

| Setting | Value |
| --- | --- |
| Initial weights | `yolo11s.pt` |
| Epochs | 50 |
| Batch size | 8 |
| Input size | 1280 |
| Optimiser | AdamW |
| Initial learning rate | 0.001 |
| Random seed | 42 |
| Multi-scale, mosaic, random scaling and mixup | Disabled |
| Early stopping | Disabled |

The training runs are saved to `training_runs/standard_resolution/` and `training_runs/mixed_resolution/`. The original runs took roughly 71 and 69 minutes, respectively, on a T4; actual runtime depends on hardware and storage performance.

Use a fresh output directory for a full reproduction. Ultralytics may append a suffix to a run name if it already exists; if this occurs, update the checkpoint paths in the evaluation cells to point to the newly trained models rather than older runs.

### 5. Evaluate and visualise

Run **Model Evaluation** after training. The notebook loads the original COCO-pretrained baseline and each fine-tuned model's `weights/best.pt` checkpoint. If compatible checkpoints already exist, training can be skipped; ensure `RUNS_DIR` and the checkpoint paths are correctly defined before evaluation.

All three models are evaluated at all four test resolutions using TorchMetrics and pycocotools. Inference uses `imgsz=1280`, confidence threshold `0.001`, NMS IoU threshold `0.7` and `max_det=300`. For the baseline, COCO person and sports ball predictions are mapped to the two target classes. Run **Results Visualization and Metrics** and **Qualitative Eval** to reproduce the tables and figures.

The following outputs are generated under `results/`:

- `evaluation_results.csv`: AP results for all 12 model-resolution combinations, including per-class AP and overall mAP.
- `resolution_improvements.csv`: mixed minus standard AP differences in percentage points.
- `player_ap50.png`, `player_ap50_95.png`, `ball_ap50.png`, `ball_ap50_95.png`: quantitative plots.
- `comparison_*.png`: qualitative prediction comparisons across models and resolutions for five sampled frames, with confidence threshold 0.25.

## Reproducibility notes

The experiments use a fixed random seed and deterministic training settings. Exact results may still vary with package versions, hardware and CUDA configuration. The notebook's saved outputs document the original runs. The experiment uses synthetic spatial degradation and a limited number of training matches; it does not establish performance on every type of naturally low-quality broadcast or quantify variability across training seeds.

## Acknowledgements

This project uses the [SoccerNet-Tracking](https://github.com/SoccerNet/sn-tracking) dataset, [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) and [TorchMetrics](https://lightning.ai/docs/torchmetrics/).
