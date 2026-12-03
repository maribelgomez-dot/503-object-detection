# Comparing Deep Learning Object Detectors: YOLOv8 vs YOLO11 vs RT-DETR

MSBA 503 Take-Home Assignment, University of San Diego

This project runs three pretrained computer-vision models on the same 10 images and compares them on **inference time**, **number of objects detected**, and **detection confidence (probability)**. It then pulls more information from the images (faces, dominant colors, brightness, contrast, sharpness, edge density, and a whole-image subject label) to show what else an image can tell us beyond object boxes.

## Models compared

| Model | Family | How it works | Parameters |
|---|---|---|---|
| **YOLOv8n** | YOLO (CNN, one-stage) | One pass of a convolutional network predicts boxes and classes at once. "n" = nano, the smallest/fastest version. | 3.2M |
| **YOLO11m** | YOLO (CNN, one-stage) | Newer YOLO generation with attention blocks. "m" = medium. | 20.1M |
| **RT-DETR-L** | DETR (Transformer) | CNN backbone feeds a transformer that predicts a set of objects directly, with no non-maximum suppression step. | 33.0M |

All three are pretrained on **COCO** (80 everyday object classes), so their outputs are directly comparable. Part A(ii) also uses **YOLO11n-cls** (ImageNet, 1,000 classes) for image-level labels and **OpenCV's Haar cascade** (a pre-deep-learning method) for faces.

## Results (10 images, Google Colab T4 GPU)

| Model | Mean time / image | Total objects | Unique classes | Mean confidence | Median confidence | Detections ≥ 0.80 |
|---|---|---|---|---|---|---|
| YOLOv8n | **17 ms** | 62 | 12 | **0.63** | 0.63 | **36%** |
| YOLO11m | 29 ms | 70 | 14 | 0.62 | **0.64** | 26% |
| RT-DETR-L | 42 ms | **131** | **20** | 0.49 | 0.42 | 15% |

**Key takeaways**
- **Speed vs. coverage:** YOLOv8n was about 2.5x faster than RT-DETR-L, but RT-DETR-L found more than twice as many objects, especially in crowds (23 objects at the Padres game vs 7-8).
- **Coverage costs confidence:** RT-DETR-L's extra detections were much less certain (median 0.42 vs ~0.63).
- **Mistakes:** YOLO11m called a running dog a **sheep** (0.87). The ImageNet classifier labelled the same dog a *Bedlington terrier* (0.80), a breed known for looking like a lamb. All three detectors called the balloons in `playing.jpg` "sports balls" because COCO has no balloon class.
- **Old vs new face/person detection:** the Haar face detector matched the deep learning models only on a front-facing group photo (5 vs 5). It found 0 faces in the Padres crowd where RT-DETR-L found 19 people.

![Model comparison](results/model_comparison.png)

All per-image tables (time, objects, labels, mean/max confidence for every model × image) and the Part A(ii) feature table are printed in the notebook.

## Repository contents

```
├── object_detection_comparison.ipynb   # all code, comments, and printed outputs
├── requirements.txt                    # Python packages
├── results/model_comparison.png        # speed / count / confidence charts
└── README.md
```

Images are **not** included in this repo (see below for how to supply your own).

## Images to use

- **How many:** at least **10** (this run used 10). More images give a more reliable comparison.
- **File types:** `.jpg`, `.jpeg`, or `.png`. iPhone `.HEIC` files need converting to JPG first.
- **Content:** real photos of everyday scenes containing objects the models know. They detect the 80 **COCO classes**: people, vehicles, animals (dog, cat, bird, horse), sports gear, food (sandwich, cake, apple), and indoor items (cup, laptop, TV, keyboard, cell phone). See the [full COCO class list](https://docs.ultralytics.com/datasets/detect/coco/).
- **Mix it up for a fair test:** include crowded scenes (sports, concerts), single-subject photos (a pet, a coffee mug), indoor and outdoor shots. Crowds are where the models differ most.
- **Size:** any resolution works; the models resize to 640 px internally.
- **Avoid:** drawings, cartoons, or paintings (the models are trained on real photos), and images you don't have the right to use.

**Images used in this run:** `coffee mug.jpg`, `concert.jpg`, `fans.jpg`, `happydog.jpg`, `kids.jpg`, `laptop.jpg`, `padres game.jpg`, `playing.jpg`, `runningdog.jpg`, `sandwhich.jpg`. That covers crowds (concert, fans, Padres game), animals (two dogs), food (sandwich, coffee mug), people (kids, playing), and indoor objects (laptop).

## How to run

**Google Colab (recommended)**
1. Open [colab.research.google.com](https://colab.research.google.com) → **File → Upload notebook** → `object_detection_comparison.ipynb`.
2. **Runtime → Change runtime type → T4 GPU**.
3. Run the **install cell** (section 0), then **Runtime → Restart session**.
4. Run the **upload cell** and select all your images at once.
5. **Runtime → Run all.** The Setup cell should print `Device: GPU` and `face detector available: True`.

**Local Python 3.9+**
```bash
pip install -r requirements.txt
jupyter notebook object_detection_comparison.ipynb
```
Put images in an `images/` folder next to the notebook and skip the Colab upload cell.

Model weights (6-65 MB each) download automatically from the Ultralytics GitHub releases on first run. Annotated images and CSVs are saved to `outputs/`.

**Settings** (top of the notebook): `IMAGE_DIR`, `CONF_MIN` (minimum confidence to count a detection, default 0.25), and `OUTPUT_DIR`.

**Why OpenCV is pinned below version 5:** OpenCV 5 removed the Haar face detector from the main package. The install cell installs matching 4.x versions so Part A(ii) works.

## Notes on the method

- Each model is **warmed up** on a blank image first so one-time setup cost doesn't inflate the first image's time.
- Time is wall-clock time of the `predict()` call only, measured with `time.perf_counter()`.
- A detection counts only if its confidence is ≥ 0.25. Raising this lowers object counts, especially for RT-DETR-L.
- On CPU all models are roughly 10-50x slower, but the speed ranking stays the same.

## Part A(ii): extra features

| Feature | Method | Why it's useful |
|---|---|---|
| Face count | Haar cascade (OpenCV, pre-deep-learning) | People counting, privacy blurring, photo tagging |
| Dominant colors | k-means clustering on pixels | Visual search, brand consistency, auto-tagging |
| Brightness, contrast | Mean and std. dev. of pixel intensity | Flag dark or washed-out photos |
| Sharpness | Variance of the Laplacian | Catch blurry photos (quality control) |
| Edge density | Canny edge detector | Measures clutter; busy crowd shots scored highest |
| Subject label | YOLO11n-cls (ImageNet) | Names things outside COCO's 80 classes (dog breeds, scoreboard, balloon) |

## Tools

[Ultralytics](https://docs.ultralytics.com) (YOLOv8, YOLO11, RT-DETR), PyTorch, OpenCV, pandas, matplotlib, Google Colab.
