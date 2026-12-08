"""
app.py - AI-Based Crop Disease Detector (SDG 2: Zero Hunger)

A self-contained Streamlit app. Run it with:
    streamlit run app.py

It needs the trained model next to this file:
    output/crop_disease_model.keras
    output/class_names.json

Features
  * Diagnose   : upload or capture a leaf photo -> disease, confidence, top predictions,
                 photo-quality check, treatment (organic + chemical), symptoms, prevention,
                 downloadable report
  * Batch      : analyse up to 20 photos at once, summary chart, CSV download
  * History    : every diagnosis of this session, CSV download
  * Library    : searchable guide to all diseases (works without a photo)
  * About      : how it works, model facts, limitations
"""

import json
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_DIR = os.path.join(BASE_DIR, "output")
MODEL_FILE = "crop_disease_model.keras"
CLASSES_FILE = "class_names.json"
IMG_SIZE = (224, 224)
VALIDATION_ACCURACY = 96.33   # measured on the 20% validation split (update after retraining)
MAX_BATCH = 20
VERIFY_NOTE = ("This tool gives general guidance only. Always verify the result with a local "
               "agriculture expert or extension officer, and follow the product label and "
               "local safety rules before using any chemical.")

st.set_page_config(page_title="Crop Disease Detector", page_icon="🌿", layout="wide",
                   initial_sidebar_state="expanded")

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.5rem; max-width: 1150px;}
.hero {background: linear-gradient(135deg,#1b5e20 0%,#388e3c 60%,#66bb6a 100%);
       border-radius: 16px; padding: 1.5rem 1.9rem; color: #fff; margin-bottom: 1.2rem;}
.hero-title {font-size: 2rem; font-weight: 800; margin: 0 0 .25rem 0; color: #fff;}
.hero-sub {font-size: 1.02rem; margin: 0; color: #e8f5e9;}
.pill {display: inline-block; padding: .18rem .8rem; border-radius: 999px; font-size: .78rem;
       font-weight: 700; color: #fff; margin-right: .4rem;}
.crop-name {opacity: .75; font-size: .95rem; margin-top: .3rem;}
.result-title {font-size: 1.7rem; font-weight: 800; margin: .1rem 0 .4rem 0; line-height: 1.2;}
.advice {border-left: 5px solid; padding: .7rem 1rem; border-radius: 8px; margin: .55rem 0;
         background: rgba(128,128,128,.10);}
.advice b {display: block; margin-bottom: .15rem;}
.organic {border-color: #43a047;}
.chemical {border-color: #1e88e5;}
.prevent {border-color: #fb8c00;}
.symptom {border-color: #8e24aa;}
.footer-note {opacity: .65; font-size: .8rem; text-align: center; margin-top: 2rem;}
</style>
"""

# ---------------------------------------------------------------------------
# Knowledge base: disease type, symptoms, organic / chemical treatment, prevention
# (General guidance only - not a substitute for expert advice.)
# ---------------------------------------------------------------------------


def _info(kind, symptoms, organic, chemical, prevention):
    return {"type": kind, "symptoms": symptoms, "organic": organic,
            "chemical": chemical, "prevention": prevention}


DISEASES = {
    "Apple___Apple_scab": _info(
        "Fungal", "Olive-green to brown velvety spots on leaves; scabby, cracked patches on fruit.",
        "Rake and destroy fallen leaves, prune for airflow, spray sulfur or lime-sulfur early in the season.",
        "Fungicides such as captan, mancozeb or myclobutanil, following the label schedule.",
        "Clear fallen leaves every autumn, plant resistant varieties, avoid wetting the foliage."),
    "Apple___Black_rot": _info(
        "Fungal", "Brown leaf spots with purple edges ('frog-eye'), rotting fruit, cankers on branches.",
        "Prune out cankers and dead wood, remove mummified fruit, keep the orchard clean.",
        "Captan or thiophanate-methyl sprays from petal fall, per the label.",
        "Prune dead wood, remove mummified fruit, keep trees well spaced."),
    "Apple___Cedar_apple_rust": _info(
        "Fungal", "Bright yellow-orange spots on leaves, later tiny tube-like growths underneath.",
        "Remove nearby juniper/cedar galls, plant resistant varieties, use sulfur sprays.",
        "Myclobutanil or mancozeb from pink bud stage, per the label.",
        "Remove junipers/cedars near the orchard, choose resistant varieties."),
    "Cherry_(including_sour)___Powdery_mildew": _info(
        "Fungal", "White powdery coating on leaves; young leaves curl and distort.",
        "Improve airflow by pruning; spray neem oil, potassium bicarbonate or sulfur.",
        "Myclobutanil or trifloxystrobin fungicides, per the label.",
        "Prune for airflow, avoid excess nitrogen fertilizer, water at the base of the plant."),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": _info(
        "Fungal", "Long, narrow, rectangular tan-grey lesions that run along the leaf veins.",
        "Rotate crops, bury or remove crop residue, choose resistant hybrids.",
        "Strobilurin (e.g. azoxystrobin) or triazole (e.g. propiconazole) fungicide if infection is severe.",
        "Rotate crops, till in residue, plant resistant hybrids, avoid dense planting."),
    "Corn_(maize)___Common_rust_": _info(
        "Fungal", "Small, round, reddish-brown pustules on both leaf surfaces.",
        "Plant resistant hybrids and plant early; remove heavily infected plants.",
        "Azoxystrobin or propiconazole only if rust is widespread early in the season.",
        "Choose resistant hybrids and sow early."),
    "Corn_(maize)___Northern_Leaf_Blight": _info(
        "Fungal", "Long, cigar-shaped grey-green to tan lesions on the leaves.",
        "Rotate crops, manage residue, use resistant hybrids, avoid dense planting.",
        "Propiconazole or azoxystrobin fungicide at first symptoms, per the label.",
        "Rotate crops, manage residue, plant resistant hybrids."),
    "Grape___Black_rot": _info(
        "Fungal", "Small brown leaf spots with dark borders; berries shrivel into hard black 'mummies'.",
        "Remove mummified berries and infected leaves, open the canopy for airflow, use copper sprays.",
        "Myclobutanil or mancozeb from early shoot growth, per the label.",
        "Remove mummies in winter, keep the canopy open, spray protectively before bloom."),
    "Grape___Esca_(Black_Measles)": _info(
        "Fungal", "Yellow/brown 'tiger-stripe' patterns between leaf veins; dark spots on berries.",
        "No cure. Prune out infected wood in dry weather, disinfect tools, remove badly affected vines.",
        "No effective curative chemical; protect fresh pruning cuts with a fungicidal wound sealant.",
        "Disinfect pruning tools, prune in dry weather, seal large pruning wounds."),
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": _info(
        "Fungal", "Dark brown, irregular leaf spots, usually late in the season.",
        "Remove infected leaves, improve airflow, spray Bordeaux mixture or copper.",
        "Mancozeb or copper oxychloride, per the label.",
        "Improve airflow, remove infected leaves, avoid overhead irrigation."),
    "Orange___Haunglongbing_(Citrus_greening)": _info(
        "Bacterial", "Blotchy, asymmetric yellow mottling of leaves; small, lopsided, bitter fruit; tree decline.",
        "No cure. Remove and destroy infected trees, control psyllid insects with neem or horticultural oil, plant certified disease-free saplings.",
        "No chemical cure; insecticides (e.g. imidacloprid) target the psyllid that spreads it. Report suspected cases to local authorities.",
        "Plant certified healthy saplings, control the psyllid insect, remove infected trees early."),
    "Peach___Bacterial_spot": _info(
        "Bacterial", "Small dark, water-soaked leaf spots that drop out leaving holes; spotted fruit.",
        "Plant resistant varieties, avoid overhead irrigation, use copper sprays in the dormant season.",
        "Copper or oxytetracycline sprays where permitted, per the label.",
        "Choose resistant varieties, avoid overhead irrigation, keep nutrition balanced."),
    "Pepper,_bell___Bacterial_spot": _info(
        "Bacterial", "Small water-soaked spots turning brown with a yellow halo; leaves drop; scabby fruit spots.",
        "Use certified seed, rotate crops, avoid working in wet plants, spray copper-based products.",
        "Copper plus mancozeb sprays, per the label.",
        "Use certified seed, rotate crops, never handle plants when wet."),
    "Potato___Early_blight": _info(
        "Fungal", "Dark brown spots with concentric rings (target pattern) on older leaves.",
        "Rotate crops, mulch, remove infected lower leaves, spray copper or Bacillus subtilis products.",
        "Chlorothalonil, mancozeb or azoxystrobin, per the label.",
        "Rotate crops, fertilize in balance, remove infected plant debris."),
    "Potato___Late_blight": _info(
        "Fungal-like", "Large dark, water-soaked blotches on leaves with white mold underneath in humid weather; tubers rot.",
        "Act fast: remove and destroy infected plants (do not compost), use certified seed tubers, spray copper preventively.",
        "Metalaxyl/mefenoxam, cymoxanil or chlorothalonil fungicides, per the label.",
        "Use certified seed tubers, avoid overhead watering, destroy volunteer plants, spray preventively in cool wet weather."),
    "Squash___Powdery_mildew": _info(
        "Fungal", "White powdery patches on the upper leaf surface; leaves yellow and die.",
        "Spray 1 part milk to 9 parts water, potassium bicarbonate, neem oil or sulfur; improve airflow.",
        "Myclobutanil or trifloxystrobin, per the label.",
        "Space plants well, grow resistant varieties, water the soil, not the leaves."),
    "Strawberry___Leaf_scorch": _info(
        "Fungal", "Many small purple spots that enlarge and merge; leaves look scorched.",
        "Remove old infected leaves, avoid overhead watering, space plants well, renovate beds after harvest.",
        "Captan or myclobutanil, per the label.",
        "Plant disease-free runners, renovate beds after harvest, avoid overhead irrigation."),
    "Tomato___Bacterial_spot": _info(
        "Bacterial", "Small dark, greasy-looking spots on leaves and fruit, often with a yellow halo.",
        "Use certified seed, rotate crops, avoid handling wet plants, spray copper-based products.",
        "Copper plus mancozeb sprays, per the label.",
        "Use certified seed, rotate crops, never handle wet plants."),
    "Tomato___Early_blight": _info(
        "Fungal", "Brown spots with concentric rings on older, lower leaves; yellowing around the spots.",
        "Mulch, stake plants, remove infected lower leaves, spray copper or Bacillus subtilis.",
        "Chlorothalonil or mancozeb, per the label.",
        "Mulch, stake plants, rotate crops for 2-3 years, remove infected lower leaves."),
    "Tomato___Late_blight": _info(
        "Fungal-like", "Greasy grey-green blotches that turn brown, white fuzz underneath, spreads fast in cool wet weather; fruit rots.",
        "Remove and destroy infected plants, water at the base (not overhead), spray copper preventively.",
        "Chlorothalonil, mancozeb or metalaxyl-based fungicides, per the label.",
        "Space plants, water at the base, remove infected plants quickly, grow resistant varieties."),
    "Tomato___Leaf_Mold": _info(
        "Fungal", "Pale yellow spots on the top of leaves with olive-green velvety mold underneath.",
        "Improve ventilation, lower humidity, remove infected leaves, use resistant varieties, spray sulfur or copper.",
        "Chlorothalonil or mancozeb, per the label.",
        "Ventilate well, lower humidity, avoid wetting leaves."),
    "Tomato___Septoria_leaf_spot": _info(
        "Fungal", "Many small round spots with dark borders and grey centres, mostly on lower leaves.",
        "Remove infected lower leaves, mulch, rotate crops, spray copper.",
        "Chlorothalonil or mancozeb, per the label.",
        "Mulch, rotate crops, remove infected lower leaves, avoid overhead watering."),
    "Tomato___Spider_mites Two-spotted_spider_mite": _info(
        "Pest", "Tiny yellow stippling on leaves, fine webbing underneath, leaves turn bronze and dry.",
        "Spray plants with a strong jet of water, use insecticidal soap or neem oil, release predatory mites.",
        "Miticides such as abamectin, per the label. Avoid broad insecticides that kill natural predators.",
        "Keep plants well watered (drought stress favours mites), wash leaves, protect natural predators."),
    "Tomato___Target_Spot": _info(
        "Fungal", "Brown spots with concentric rings and a yellow edge on leaves and fruit.",
        "Prune for airflow, rotate crops, remove infected leaves, spray copper.",
        "Chlorothalonil or azoxystrobin, per the label.",
        "Prune for airflow, rotate crops, avoid overhead irrigation."),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": _info(
        "Viral", "Leaves curl upward and turn yellow at the edges, small crumpled leaves, stunted plants.",
        "No cure. Remove infected plants, control whiteflies (yellow sticky traps, neem oil, insect nets, reflective mulch), plant resistant varieties.",
        "No chemical cure for the virus; insecticides against whiteflies can slow its spread.",
        "Control whiteflies, use insect nets and resistant varieties, remove infected plants early."),
    "Tomato___Tomato_mosaic_virus": _info(
        "Viral", "Mottled light and dark green mosaic pattern; distorted, fern-like leaves.",
        "No cure. Remove and destroy infected plants, wash hands and disinfect tools, use certified seed and resistant varieties.",
        "No chemical treatment exists for the virus.",
        "Use certified seed, disinfect tools, wash hands, remove infected plants."),
}

HEALTHY_INFO = _info(
    "Healthy", "Leaf is evenly green with no spots, patches, curling or mold.",
    "No disease detected. Keep up good watering, spacing, crop rotation and field hygiene.",
    "No chemical treatment needed.",
    "Keep scouting your plants regularly, water at the base, balance nutrition and keep the field clean.")

UNKNOWN_INFO = _info(
    "Unknown", "No stored description for this class.",
    "Remove affected leaves, avoid overhead watering and improve airflow.",
    "Ask a local agriculture expert which product is suitable and legal in your area.",
    "Scout regularly and keep the field clean.")

TYPE_COLORS = {"Fungal": "#e65100", "Fungal-like": "#e65100", "Bacterial": "#c62828",
               "Viral": "#6a1b9a", "Pest": "#ef6c00", "Healthy": "#2e7d32", "Unknown": "#546e7a"}


def _normalize(name):
    """Lower-case and strip everything except letters/digits for forgiving matching."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


_DISEASES_NORMALIZED = {_normalize(k): v for k, v in DISEASES.items()}


def get_info(class_name):
    """Return the knowledge-base entry for a class name."""
    key = _normalize(class_name)
    if key in _DISEASES_NORMALIZED:
        return _DISEASES_NORMALIZED[key]
    if key.endswith("healthy"):
        return HEALTHY_INFO
    return UNKNOWN_INFO


def split_name(class_name):
    """'Tomato___Late_blight' -> ('Tomato', 'Late blight')."""
    crop, _, disease = class_name.partition("___")
    crop = crop.replace("_", " ").strip(" ,")
    parts = [p.replace("_", " ").strip() for p in disease.split(" ") if p.strip()]
    disease = " / ".join(parts) if parts else "Unknown"
    return crop, disease[:1].upper() + disease[1:]


def pill(text, color):
    return f'<span class="pill" style="background:{color}">{text}</span>'


# ---------------------------------------------------------------------------
# Model loading and prediction
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading AI model...")
def load_model(model_dir):
    """Load the Keras model and class names once; raise a clear error if files are missing."""
    model_path = os.path.join(model_dir, MODEL_FILE)
    classes_path = os.path.join(model_dir, CLASSES_FILE)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}. Run train.py first, or "
                                f"copy the 'output' folder next to app.py.")
    if not os.path.isfile(classes_path):
        raise FileNotFoundError(f"Class names file not found: {classes_path}")
    import tensorflow as tf  # imported here so the page appears quickly
    model = tf.keras.models.load_model(model_path)
    with open(classes_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    return model, class_names


def open_image(file):
    """Open an uploaded file as an RGB image (fixes sideways phone photos)."""
    if hasattr(file, "seek"):
        file.seek(0)
    image = Image.open(file)
    image = ImageOps.exif_transpose(image)
    image.load()
    image = image.convert("RGB")
    image.thumbnail((1280, 1280))  # keeps very large phone photos fast
    return image


def check_quality(image):
    """Simple advice about brightness and sharpness. Returns a list of warning strings."""
    gray = np.asarray(image.convert("L").resize((256, 256)), dtype="float32")
    warnings = []
    brightness = float(gray.mean())
    if brightness < 50:
        warnings.append("The photo looks very dark. Retake it in good daylight.")
    elif brightness > 215:
        warnings.append("The photo looks over-exposed. Avoid direct harsh sunlight on the leaf.")
    laplacian = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1]
                 + gray[1:-1, :-2] + gray[1:-1, 2:])
    if float(laplacian.var()) < 15:
        warnings.append("The photo looks blurry. Hold the phone steady and focus on the leaf.")
    return warnings


def predict(model, class_names, image, top_k):
    """Return [(class_name, confidence_percent), ...] sorted from best to worst."""
    array = np.expand_dims(np.array(image.resize(IMG_SIZE), dtype="float32"), axis=0)
    probabilities = np.asarray(model(array, training=False))[0]  # rescaling is inside the model
    best = np.argsort(probabilities)[::-1][:min(top_k, len(class_names))]
    return [(class_names[i], float(probabilities[i]) * 100.0) for i in best]


def build_report(file_label, results, threshold):
    """Plain-text diagnosis report for download."""
    best_name, best_conf = results[0]
    crop, disease = split_name(best_name)
    info = get_info(best_name)
    lines = [
        "CROP DISEASE DETECTOR - DIAGNOSIS REPORT",
        "=" * 44,
        f"Date       : {datetime.now():%Y-%m-%d %H:%M}",
        f"Photo      : {file_label}",
        f"Crop       : {crop}",
        f"Condition  : {disease}  ({info['type']})",
        f"Confidence : {best_conf:.1f}%"
        + ("" if best_conf >= threshold else "  (LOW - result may be wrong)"),
        "", "Top predictions:",
    ]
    for rank, (name, conf) in enumerate(results, start=1):
        c, d = split_name(name)
        lines.append(f"  {rank}. {c} - {d}: {conf:.1f}%")
    lines += ["", f"Symptoms   : {info['symptoms']}", f"Organic    : {info['organic']}",
              f"Chemical   : {info['chemical']}", f"Prevention : {info['prevention']}",
              "", "NOTE: " + VERIFY_NOTE]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Page setup, sidebar and model
# ---------------------------------------------------------------------------
st.markdown(CSS, unsafe_allow_html=True)
st.session_state.setdefault("history", [])
st.session_state.setdefault("logged_ids", set())
st.session_state.setdefault("batch_df", None)

with st.sidebar:
    st.markdown("## 🌿 Crop Disease Detector")
    st.caption("AI plant-health assistant · SDG 2 Zero Hunger")
    st.markdown("#### Settings")
    threshold = st.slider("Minimum confidence for a reliable result (%)", 30, 95, 60, 5)
    top_k = st.slider("Number of predictions to show", 1, 5, 3)
    with st.expander("Advanced"):
        model_dir = st.text_input("Model folder", value=DEFAULT_MODEL_DIR)

model, class_names, model_error = None, [], None
try:
    model, class_names = load_model(model_dir)
except Exception as error:  # show a friendly message instead of crashing the app
    model_error = str(error)

with st.sidebar:
    st.markdown("#### Model status")
    if model is not None:
        st.success(f"Model loaded · {len(class_names)} classes")
        st.metric("Validation accuracy", f"{VALIDATION_ACCURACY:.2f}%")
    else:
        st.error("Model not loaded")
    st.markdown("#### 📸 Photo tips")
    st.markdown("- One leaf, filling the frame\n- Good daylight, no harsh shadows\n"
                "- Plain background if possible\n- Keep the camera steady and in focus")

st.markdown(
    '<div class="hero"><div class="hero-title">🌿 AI-Based Crop Disease Detector</div>'
    '<p class="hero-sub">Upload a leaf photo and get an instant diagnosis, treatment options '
    'and prevention tips, to protect your harvest and support zero hunger.</p></div>',
    unsafe_allow_html=True)

tab_diag, tab_batch, tab_hist, tab_lib, tab_about = st.tabs(
    ["🔍 Diagnose", "🗂️ Batch analysis", "🕘 History", "📚 Disease library", "ℹ️ About"])


# ---------------------------------------------------------------------------
# Tab 1: Diagnose
# ---------------------------------------------------------------------------
def show_diagnosis(image, results, file_label):
    best_name, best_conf = results[0]
    crop, disease = split_name(best_name)
    info = get_info(best_name)
    reliable = best_conf >= threshold

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.image(image, caption="Your photo", use_container_width=True)
    with right:
        with st.container(border=True):
            st.markdown(pill(info["type"], TYPE_COLORS.get(info["type"], "#546e7a"))
                        + pill("Reliable" if reliable else "Low confidence",
                               "#2e7d32" if reliable else "#f9a825"), unsafe_allow_html=True)
            st.markdown(f'<div class="crop-name">{crop}</div>'
                        f'<div class="result-title">{disease}</div>', unsafe_allow_html=True)
            st.metric("Confidence", f"{best_conf:.1f}%")
            st.progress(min(int(round(best_conf)), 100))
        if not reliable:
            st.warning(f"Confidence is below {threshold}%, so this result may be wrong. Retake "
                       f"the photo (one leaf, good light, plain background) or ask an expert.")

    st.markdown("#### Top predictions")
    table = pd.DataFrame({
        "Crop": [split_name(n)[0] for n, _ in results],
        "Condition": [split_name(n)[1] for n, _ in results],
        "Confidence (%)": [round(c, 1) for _, c in results]})
    st.dataframe(table, hide_index=True, use_container_width=True, column_config={
        "Confidence (%)": st.column_config.ProgressColumn(
            "Confidence (%)", format="%.1f%%", min_value=0, max_value=100)})

    st.markdown("#### Recommended action")
    t_treat, t_symptoms, t_prevent = st.tabs(["💊 Treatment", "🔎 Symptoms", "🛡️ Prevention"])
    with t_treat:
        st.markdown(f'<div class="advice organic"><b>🌱 Organic option</b>{info["organic"]}</div>'
                    f'<div class="advice chemical"><b>🧪 Chemical option</b>{info["chemical"]}</div>',
                    unsafe_allow_html=True)
    with t_symptoms:
        st.markdown(f'<div class="advice symptom"><b>Typical symptoms</b>{info["symptoms"]}</div>',
                    unsafe_allow_html=True)
        st.caption("Compare these with your plant to double-check the AI result.")
    with t_prevent:
        st.markdown(f'<div class="advice prevent"><b>How to prevent it</b>{info["prevention"]}</div>',
                    unsafe_allow_html=True)
    st.caption("⚠️ " + VERIFY_NOTE)

    st.download_button("⬇️ Download report (.txt)", build_report(file_label, results, threshold),
                       file_name="crop_disease_report.txt", mime="text/plain")


with tab_diag:
    if model is None:
        st.error(f"The AI model could not be loaded. {model_error}")
    else:
        mode = st.radio("Input method", ["📁 Upload photo", "📷 Use camera"], horizontal=True,
                        label_visibility="collapsed")
        if mode.startswith("📁"):
            source = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"],
                                      label_visibility="collapsed")
        else:
            source = st.camera_input("Take a photo of one leaf", label_visibility="collapsed")

        if source is None:
            st.info("👆 Add a clear photo of a **single leaf** to start. On a phone, the upload "
                    "button also lets you take a photo directly.")
        else:
            try:
                image = open_image(source)
            except (UnidentifiedImageError, OSError):
                st.error("That file could not be read as an image. Please try another photo.")
                image = None
            if image is not None:
                for message in check_quality(image):
                    st.warning("📷 " + message)
                try:
                    with st.spinner("Analysing leaf..."):
                        results = predict(model, class_names, image, top_k)
                except Exception as error:
                    st.error(f"Prediction failed: {error}")
                    results = None
                if results:
                    file_label = getattr(source, "name", "photo")
                    show_diagnosis(image, results, file_label)
                    # Log each photo once in the session history.
                    file_id = getattr(source, "file_id", None) or f"{file_label}-{source.size}"
                    if file_id not in st.session_state.logged_ids:
                        st.session_state.logged_ids.add(file_id)
                        crop, disease = split_name(results[0][0])
                        st.session_state.history.append({
                            "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "Photo": file_label, "Crop": crop, "Condition": disease,
                            "Type": get_info(results[0][0])["type"],
                            "Confidence (%)": round(results[0][1], 1),
                            "Reliable": "Yes" if results[0][1] >= threshold else "No"})

# ---------------------------------------------------------------------------
# Tab 2: Batch analysis
# ---------------------------------------------------------------------------
with tab_batch:
    if model is None:
        st.error(f"The AI model could not be loaded. {model_error}")
    else:
        st.write(f"Analyse up to **{MAX_BATCH}** leaf photos at once, for example from different "
                 f"parts of a field.")
        files = st.file_uploader("Leaf photos", type=["jpg", "jpeg", "png"],
                                 accept_multiple_files=True, key="batch_files",
                                 label_visibility="collapsed")
        if files and len(files) > MAX_BATCH:
            st.warning(f"Only the first {MAX_BATCH} photos will be analysed.")
        if files and st.button("🔬 Analyse all photos", type="primary"):
            rows, bar = [], st.progress(0, text="Analysing...")
            batch = files[:MAX_BATCH]
            for index, file in enumerate(batch, start=1):
                try:
                    best_name, best_conf = predict(model, class_names, open_image(file), 1)[0]
                    crop, disease = split_name(best_name)
                    rows.append({"Photo": file.name, "Crop": crop, "Condition": disease,
                                 "Type": get_info(best_name)["type"],
                                 "Confidence (%)": round(best_conf, 1),
                                 "Reliable": "Yes" if best_conf >= threshold else "No"})
                except Exception:
                    rows.append({"Photo": file.name, "Crop": "-", "Condition": "Could not read image",
                                 "Type": "-", "Confidence (%)": 0.0, "Reliable": "No"})
                bar.progress(index / len(batch), text=f"Analysed {index} of {len(batch)}")
            bar.empty()
            st.session_state.batch_df = pd.DataFrame(rows)

        df = st.session_state.batch_df
        if df is not None and not df.empty:
            healthy = int((df["Type"] == "Healthy").sum())
            unreliable = int((df["Reliable"] == "No").sum())
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Photos analysed", len(df))
            c2.metric("Healthy", healthy)
            c3.metric("Diseased / pests", len(df) - healthy - int((df["Type"] == "-").sum()))
            c4.metric("Low confidence", unreliable)
            st.markdown("##### Conditions found")
            st.bar_chart(df["Condition"].value_counts())
            st.dataframe(df, hide_index=True, use_container_width=True, column_config={
                "Confidence (%)": st.column_config.ProgressColumn(
                    "Confidence (%)", format="%.1f%%", min_value=0, max_value=100)})
            st.download_button("⬇️ Download results (.csv)", df.to_csv(index=False).encode("utf-8"),
                               file_name="batch_results.csv", mime="text/csv")

# ---------------------------------------------------------------------------
# Tab 3: History
# ---------------------------------------------------------------------------
with tab_hist:
    history = st.session_state.history
    if not history:
        st.info("No diagnoses yet. Photos you analyse in the **Diagnose** tab appear here "
                "for this session.")
    else:
        hist_df = pd.DataFrame(history)
        st.dataframe(hist_df.iloc[::-1], hide_index=True, use_container_width=True)
        col_a, col_b = st.columns([1, 1])
        col_a.download_button("⬇️ Download history (.csv)", hist_df.to_csv(index=False).encode("utf-8"),
                              file_name="diagnosis_history.csv", mime="text/csv")
        if col_b.button("🗑️ Clear history"):
            st.session_state.history = []
            st.session_state.logged_ids = set()
            st.rerun()

# ---------------------------------------------------------------------------
# Tab 4: Disease library (works without a photo)
# ---------------------------------------------------------------------------
with tab_lib:
    st.write("Look up any disease without a photo: symptoms, treatment and prevention.")
    entries = []
    for class_name, info in DISEASES.items():
        crop, disease = split_name(class_name)
        entries.append((crop, disease, info))
    entries.sort(key=lambda e: (e[0], e[1]))

    col1, col2 = st.columns([1, 2])
    crop_choice = col1.selectbox("Crop", ["All crops"] + sorted({e[0] for e in entries}))
    search = col2.text_input("Search", placeholder="e.g. blight, rust, virus, mite")

    shown = 0
    for crop, disease, info in entries:
        if crop_choice != "All crops" and crop != crop_choice:
            continue
        haystack = f"{crop} {disease} {info['type']} {info['symptoms']}".lower()
        if search and search.lower() not in haystack:
            continue
        shown += 1
        with st.expander(f"{crop} - {disease}  ·  {info['type']}"):
            st.markdown(pill(info["type"], TYPE_COLORS.get(info["type"], "#546e7a")),
                        unsafe_allow_html=True)
            st.markdown(f'<div class="advice symptom"><b>🔎 Symptoms</b>{info["symptoms"]}</div>'
                        f'<div class="advice organic"><b>🌱 Organic option</b>{info["organic"]}</div>'
                        f'<div class="advice chemical"><b>🧪 Chemical option</b>{info["chemical"]}</div>'
                        f'<div class="advice prevent"><b>🛡️ Prevention</b>{info["prevention"]}</div>',
                        unsafe_allow_html=True)
    if shown == 0:
        st.info("No matching disease found. Try a different word.")
    st.caption("⚠️ " + VERIFY_NOTE)

# ---------------------------------------------------------------------------
# Tab 5: About
# ---------------------------------------------------------------------------
with tab_about:
    st.markdown("### How it works")
    a1, a2, a3 = st.columns(3)
    a1.markdown("**1. 📸 Capture**\n\nTake or upload a clear photo of one leaf.")
    a2.markdown("**2. 🧠 Analyse**\n\nA MobileNetV2 neural network compares the leaf with "
                "thousands of examples of healthy and diseased leaves.")
    a3.markdown("**3. 💡 Act**\n\nGet the likely disease, how sure the AI is, and organic and "
                "chemical treatment options.")
    st.markdown("### Why it matters (SDG 2: Zero Hunger)")
    st.write("Crop diseases destroy a large share of the world's harvest each year, and small "
             "farmers often cannot reach an expert quickly. Early, low-cost detection helps "
             "farmers protect yield and income and supports food security.")
    st.markdown("### Model facts")
    st.table(pd.DataFrame({
        "Item": ["Architecture", "Training method", "Dataset", "Classes", "Validation accuracy"],
        "Value": ["MobileNetV2 (ImageNet pre-trained)",
                  "Transfer learning + fine-tuning of the top 30 layers",
                  "PlantVillage (about 54,000 leaf images)",
                  str(len(class_names)) if class_names else "38",
                  f"{VALIDATION_ACCURACY:.2f}%"]}).set_index("Item"))
    st.markdown("### Limitations")
    st.markdown("- Trained on PlantVillage photos (plain backgrounds); results on real field photos "
                "can be lower.\n- Covers only the crops and diseases in the dataset.\n"
                "- A high confidence score is not a guarantee; some similar-looking diseases "
                "(for example tomato early blight and target spot) can be confused.\n"
                "- Treatment text is general guidance, not a prescription.")
    st.warning(VERIFY_NOTE)

st.markdown('<div class="footer-note">AI-Based Crop Disease Detector · SDG 2 Zero Hunger · '
            'Dataset: PlantVillage (CC BY-NC-SA 4.0)</div>', unsafe_allow_html=True)
