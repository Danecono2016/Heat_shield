# Heat Shield Defect Detection

Automated visual inspection of stamped automotive heat shields. A camera images each part, a YOLOv8s detector finds defects, and the station gives an **OK**, **NG** or **REIMAGE** verdict that can go to the line PLC and the ERP log.

M.Eng. project, W Booth School of Engineering Practice and Technology, McMaster University, with Ascension Automation Solutions Ltd. (Cambridge, ON). **Project page: https://danecono2016.github.io/heat-shield/**

Presented at CVIS 2026 as *Benchmarking Object Detectors and Classifiers on Defects in Automotive Heat Shields*: Daniel Ebere, Timothy Reinhart, Seshasai Srinivasan, Zhen Gao.

## The problem

Heat shields are thin, stamped aluminium parts with curved, reflective surfaces. Under factory lighting, small defects such as splits, dents and scratches are hidden by glare and shadow. Today they are checked by eye, which is subjective and tiring, so defects get missed and reach the customer.

Automating the check is hard for three reasons:

1. **Few defect images.** Defective parts are rare, so there is little to train on.
2. **Imbalanced classes.** Splits are common; dents and scratches are rare.
3. **Camera changes.** A model trained on one camera angle or light set-up can fail on another.

A missed defect costs far more than a good part sent for a second look, so the system is tuned for **recall** (catch every defect) first and precision second.

The question this project answers: **does data preparation or model choice matter more?**

## Data

| | |
|---|---|
| Parts | 49 heat shields (41 defective, 8 defect-free) from the industrial partner |
| Images | 837 at 1936 × 1464, Teledyne FLIR Blackfly S (Sony IMX183 mono) |
| Camera views | Primary oblique view (439 images), secondary overhead view (398 images) |
| Labels | 530 defects in 7 classes |
| Split | 75 : 15 : 10 by **physical shield**, before tiling, so no part appears in both train and test |
| Test set | 142 tiles holding 89 defects, fixed for every experiment |

The seven classes, with labelled instances: edge defect (91), split (129), dent (38), scratch (53), unhemming (66), cut off (77), hole defect (76).

The images belong to the industrial partner and are not in this repository.

## Method

```
image ─▶ grayscale ─▶ CLAHE (clip 2.0, 8×8) ─▶ 640×640 tiles, stride 512 ─▶ YOLOv8s ─▶ merge boxes ─▶ OK / NG / REIMAGE
```

- **CLAHE** evens out glare and shadow on the reflective metal.
- **Tiling** keeps small defects at full resolution instead of shrinking the whole image to 640 px.
- **Augmentation** on training tiles only: 4 offline copies (rotation, flips, scaling, brightness/contrast, blur, noise) plus YOLO's runtime mosaic.
- **Second camera view** added to training so the model doesn't depend on one set-up.
- **Training:** COCO-pretrained, 640 × 640, 200 epochs. Scored at confidence 0.25 and IoU ≥ 0.50, with macro-F2 to weight recall.

A second branch tested whether a classifier could name the defect type from a crop: DINOv2-S and ResNet50-CBAM-FCANet on 422 ground-truth crops, 4-fold cross-validation.

## Results

**Data preparation lifted recall from 5.7% to 98.1%.** YOLOv8s macro recall on the same test set:

| Exp. | What was added | Train tiles | Macro recall |
|---|---|---:|---:|
| 1A | Raw images (baseline) | 461 | 5.7% |
| 1B | Grayscale + CLAHE + tiling | 548 | 56.7% |
| 1C | 1B + offline augmentation | 4,670 | 69.8% |
| 1D | 1B + runtime augmentation | 548 | 89.0% |
| 1E | Offline + runtime augmentation | 4,670 | 90.5% |
| **2E** | **1E + second camera view** | **5,440** | **98.1%** |

**The small model beat larger and newer ones.** All trained on 2E:

| Detector | Macro recall |
|---|---:|
| YOLOv8n | 86% |
| **YOLOv8s** | **98%** |
| YOLOv8m | 85% |
| YOLO11n | 82% |
| YOLO11s | 92% |

YOLOv8s found **87 of 89** test defects (98.1% macro recall, 94.7% macro precision, 97.8% mAP50) at **120 frames per second**.

### Real detections

Output of the trained YOLOv8s on held-out test tiles (shields it never saw in training). Coral boxes are the model's detections with confidence; green boxes are the human annotations. The last tile is defect-free and the model correctly found nothing.

| Edge defect (0.95) | Split (0.89) | Dent (0.95) | Scratch (0.94) |
|:---:|:---:|:---:|:---:|
| ![Edge defect](docs/detections/edge_defect.webp) | ![Split](docs/detections/split.webp) | ![Dent](docs/detections/dent.webp) | ![Scratch](docs/detections/scratch.webp) |
| **Unhemming (0.93)** | **Cut off (0.95)** | **Hole defect (0.93)** | **No defect: OK** |
| ![Unhemming](docs/detections/unhemming.webp) | ![Cut off](docs/detections/cut_off.webp) | ![Hole defect](docs/detections/hole_defect.webp) | ![Clean part](docs/detections/clean.webp) |

**Crop classifiers:** DINOv2-S reached 88.9% ± 4.5% macro accuracy, ResNet50-CBAM-FCANet 87.2% ± 4.3%. Dents were hardest, because they look like normal surface shape.

**Operating point for the line.** Lowering the confidence threshold trades false rejects for fewer misses:

| Confidence | Defective tiles passed (miss rate α) | Good tiles rejected (false-reject rate β) |
|---:|---:|---:|
| 0.25 | 1 of 86 (1.2%) | 1 of 56 (1.8%) |
| 0.02 | 1 of 86 (1.2%) | 3 of 56 (5.4%) |
| 0.001 | 1 of 86 (1.2%) | 30 of 56 (53.6%) |

**Conclusion:** data preparation and a second camera view raised recall more than a bigger or newer detector did.

## Repository layout

```
deploy/
  inspect_part.py     inspection station: image, folder or camera in, OK/NG/REIMAGE out
  config.yaml         threshold, preprocessing, quality gate, log path, PLC link
configs/
  yolov8s_exp2e.yaml  training settings of the best model
  dataset.yaml        YOLO dataset template with the 7 class names
app/                  PyTorch classifier experiments (ResNet, ViT, hybrids, ensemble)
  train.py            train a classifier on CIFAR-10/100 or your own ImageFolder data
  trainer.py          epoch loop and checkpoints
  data.py             datasets and augmentation
  predict.py          predict a folder of images with one checkpoint
  ensemble.py         weighted ResNet + ViT ensemble (1.2 : 0.9) on one image
  realtime.py         the same ensemble on a live USB camera
cnn_image_classifier.py, train_cnn.py   early standalone CNN experiments
Benchmarking_YOLOv11_Against_RF_DETR_...pdf   earlier benchmarking write-up
```

## Install

Python 3.10 or newer. A CUDA GPU is recommended for training; inference also runs on CPU.

```bash
git clone https://github.com/Danecono2016/Heat_shield.git
cd Heat_shield
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

## Train the detector

1. Preprocess images to grayscale + CLAHE, cut 640 × 640 tiles with stride 512, and split by shield ID.
2. Arrange them in YOLO format and set `path` in `configs/dataset.yaml`.
3. Train and test:

```bash
yolo detect train cfg=configs/yolov8s_exp2e.yaml data=configs/dataset.yaml
yolo detect val model=runs/detect/Exp2E_yolov8s/weights/best.pt data=configs/dataset.yaml split=test conf=0.25 iou=0.5
```

Copy the resulting `best.pt` to `models/best.pt`. Weights are not committed because they are trained on partner data; `models/` is in `.gitignore`.

## Deploy the inspection station

The station script runs the same preprocessing as training, tiles the full image, merges duplicate boxes across tiles, and gives one verdict per part.

| Verdict | Meaning | Line action |
|---|---|---|
| OK | No defect at or above the threshold | Pass the part |
| NG | At least one defect found | Reject the part |
| REIMAGE | Image too dark, too bright or blurred to judge | Re-seat and capture again |

```bash
# one image
python deploy/inspect_part.py --weights models/best.pt --source part_001.png

# a folder, saving annotated images
python deploy/inspect_part.py --weights models/best.pt --source captures/ --save-dir results/

# live camera: SPACE inspects the current frame, Q quits
python deploy/inspect_part.py --weights models/best.pt --source 0 --show
```

Example output:

```
hs_001_3_t000: NG       3 defect(s), top: edge_defect 0.90  (2750 ms, first call includes model warm-up)
hs_002_DEFECT_t003: NG  1 defect(s), top: dent 0.42  (47 ms)
```

Every part is appended to `logs/inspections.csv` (timestamp, part ID, verdict, reason, defect classes, time in ms) for import into the ERP system.

**PLC link.** Set `plc: {host: ..., port: ...}` in `deploy/config.yaml` and each verdict is sent as one JSON line over TCP, for example `{"part_id": "cam_..._0001", "verdict": "NG", "n_defects": 2}`. If your PLC speaks Modbus TCP or OPC UA instead, replace `send_to_plc()` in `inspect_part.py`.

**Before production:**

- Choose the threshold with the plant. `conf: 0.02` is the default because it kept the miss rate at 1.2% with 5.4% false rejects on the test set.
- Tune `min_brightness`, `max_brightness` and `min_sharpness` on your own camera and lights, using a few deliberately bad captures.
- Validate on parts the model has never seen and log operator overrides; retrain on confirmed false rejects.

## Known gaps

- `app/` imports a `models.py` (ResNet101-CBAM-FCA, sinusoidal ViT, hybrid) that is not in the repository yet, so those scripts won't run until it is added. The YOLO detector in `deploy/` does not depend on it.
- One training run per experiment (single seed); repeated seeds would give error bars.

## Next steps

- Generate synthetic dent and scratch images to balance the rare classes.
- Retrain on false rejects confirmed by operators.
- Train on defect-free parts so new, unseen defect types can be flagged.

## Acknowledgements

Maureen Sahar (Ascension Automation Solutions) for help with data collection, and Salman Bawa and Richard Allen for coordinating the project at McMaster.
