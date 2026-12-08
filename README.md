# 🌿 AI-Based Crop Disease Detector (SDG 2 – Zero Hunger)

Take a photo of a plant leaf, and the system tells you which disease it may have and
suggests organic and chemical treatment options. It uses **MobileNetV2 transfer learning**
(TensorFlow/Keras) trained on the **PlantVillage** dataset, and exports a small
**TensorFlow Lite** model that can run offline on a phone.

> ⚠️ This tool gives general guidance only. Always verify the result with a local
> agriculture expert before applying any treatment.

## Project files

| File | Purpose |
|------|---------|
| `train.py` | Trains the model, evaluates it, saves `.keras`, `class_names.json`, `.tflite`, confusion matrix |
| `predict.py` | Command-line prediction: top 3 results, low-confidence warning, treatment advice |
| `app.py` | Streamlit web app (upload or camera photo) |
| `requirements.txt` | Python packages |

## 1. Setup

Requires **Python 3.9 – 3.12**.

```bash
# (recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## 2. Download the dataset (Kaggle)

1. Create a free account at https://www.kaggle.com and download your API token
   (Account → *Create New Token*; save `kaggle.json` to `~/.kaggle/`, or `C:\Users\<you>\.kaggle\` on Windows).
2. Download and unzip PlantVillage:

```bash
pip install kaggle
kaggle datasets download -d abdallahalidev/plantvillage-dataset
unzip plantvillage-dataset.zip -d plantvillage_raw
```

(You can also download the zip manually from
https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset.)

3. Use the **color** images, with one folder per class:

```
dataset/
├── Apple___Apple_scab/        *.jpg
├── Apple___Black_rot/         *.jpg
├── Tomato___Late_blight/      *.jpg
└── ...
```

If your unzipped folder has an extra level (for example `plantvillage dataset/color/`),
just point `--data_dir` at the folder that **directly contains** the class folders:

```bash
python train.py --data_dir "plantvillage_raw/plantvillage dataset/color"
```

## 3. Train

```bash
python train.py --data_dir dataset --epochs 5 --batch_size 32 --out_dir output
```

| Option | Meaning | Default |
|--------|---------|---------|
| `--data_dir` | Folder with the class sub-folders | `dataset` |
| `--epochs` | Epochs for phase 1 (new head, frozen base) | `5` |
| `--fine_tune_epochs` | Epochs for phase 2 (top 30 layers, low learning rate) | `5` |
| `--batch_size` | Images per step (lower if memory runs out) | `32` |
| `--out_dir` | Where results are saved | `output` |

Tip: do a quick test run first with `--epochs 1 --fine_tune_epochs 1`.
Training on the full dataset (~54,000 images) is much faster with a GPU
(or use free Google Colab with a GPU runtime). The first run needs internet to download
the ImageNet weights.

Output folder after training:

```
output/
├── crop_disease_model.keras   # full model (used by predict.py and app.py)
├── crop_disease_model.tflite  # small model for phones (offline)
├── class_names.json           # class order used by the model
├── confusion_matrix.png
├── best_phase1.keras          # checkpoints
└── best_phase2.keras
```

## 4. Predict from the command line

```bash
python predict.py path/to/leaf.jpg
python predict.py path/to/leaf.jpg --model_dir output
```

You get the top 3 predictions with confidence, a warning if confidence is below 60%,
and organic and chemical treatment suggestions.

## 5. Run the web app

```bash
streamlit run app.py
```

`app.py` is self-contained (it does not need `predict.py`) and only needs `output/crop_disease_model.keras`
and `output/class_names.json` next to it. Features:

| Tab | What it does |
|-----|--------------|
| 🔍 Diagnose | Upload or camera photo, photo-quality check (dark/blurry), disease + crop + type, confidence, top predictions, treatment (organic and chemical), symptoms, prevention, downloadable report |
| 🗂️ Batch analysis | Analyse up to 20 photos at once, summary chart, CSV download |
| 🕘 History | All diagnoses of the session, CSV download |
| 📚 Disease library | Searchable guide to every disease, no photo needed |
| ℹ️ About | How it works, model facts, limitations |

The sidebar lets you change the minimum confidence for a "reliable" result and the number of predictions shown.

## 5b. Use it on a phone

### Option 1: Same Wi-Fi (no setup, works today)
1. Connect the phone and the laptop to the **same Wi-Fi**.
2. On the laptop run `streamlit run app.py`, then run `ipconfig` and note the **IPv4 Address** (e.g. 192.168.1.23).
3. On the phone's browser open `http://192.168.1.23:8501`.
4. In the **Upload / take photo** tab tap *Browse files* and choose **Take Photo**.
   (The *Live camera* tab needs https, so it will not work on this plain http link.)
5. If the page does not open, allow Python/Streamlit through Windows Firewall (Private networks).

### Option 2: Public link (works anywhere with internet, camera included)
1. Create a free GitHub account and a new repository.
2. Upload these files: `app.py`, `predict.py`, `requirements.txt`, `.gitignore`,
   and the folder `output` containing only `crop_disease_model.keras` and `class_names.json`.
3. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**, pick the repository and `app.py`.
4. Open **Advanced settings** and choose **Python 3.12** (TensorFlow does not support newer versions).
5. Click **Deploy**. After a few minutes you get a link like `https://your-app.streamlit.app`.
   Open it on any phone; on the phone's browser menu choose **Add to Home screen** to get an app-like icon.

Note: both options need the laptop or the cloud to run the model. For a fully offline phone app,
`output/crop_disease_model.tflite` must be built into an Android/iOS app (see section 6).

## 6. Offline use on a phone

`output/crop_disease_model.tflite` can be bundled into an Android, iOS or Flutter app
using the TensorFlow Lite library. The model expects a **224×224 RGB image with raw
pixel values (0–255)**: rescaling is built into the model. The output is a list of
probabilities in the same order as `class_names.json`. Ship the treatment dictionary from
`predict.py` with the app so advice also works offline.

## Troubleshooting

- **"Dataset folder ... was not found"** – check the `--data_dir` path.
- **"Found 0/1 class folders"** – point `--data_dir` at the folder that directly contains the class folders.
- **"Model file not found"** – run `train.py` first, or pass `--model_dir`.
- **Out of memory** – use `--batch_size 16`.
- **Low confidence on real photos** – PlantVillage photos have plain backgrounds; photograph a single leaf in
  good light against a plain background, or add field photos to the dataset and retrain.
