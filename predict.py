"""
predict.py - Identify a plant disease from a leaf photo and show treatment advice.

Example:
    python predict.py leaf.jpg
    python predict.py leaf.jpg --model_dir output

This file is also imported by app.py, so the functions below are reusable.
"""

import argparse
import json
import os
import re
import sys

import numpy as np
from PIL import Image, UnidentifiedImageError

IMG_SIZE = (224, 224)
LOW_CONFIDENCE = 60.0      # warn the user if the best guess is below this percentage
MODEL_FILENAME = "crop_disease_model.keras"
CLASS_NAMES_FILENAME = "class_names.json"

VERIFY_NOTE = ("Always verify this result with a local agriculture expert or extension "
               "officer before applying treatments. Follow the product label and local "
               "safety rules for any chemical.")

# ---------------------------------------------------------------------------
# Treatment advice (general guidance only - not a substitute for expert advice)
# Keys follow the PlantVillage class names; matching ignores case, spaces and
# punctuation, so small naming differences between dataset versions still work.
# ---------------------------------------------------------------------------
TREATMENTS = {
    "Apple___Apple_scab": {
        "organic": "Rake and destroy fallen leaves, prune for airflow, spray sulfur or lime-sulfur early in the season.",
        "chemical": "Fungicides such as captan, mancozeb or myclobutanil, following the label schedule."},
    "Apple___Black_rot": {
        "organic": "Prune out cankers and dead wood, remove mummified fruit, keep the orchard clean.",
        "chemical": "Captan or thiophanate-methyl sprays from petal fall, per the label."},
    "Apple___Cedar_apple_rust": {
        "organic": "Remove nearby juniper/cedar galls, plant resistant varieties, use sulfur sprays.",
        "chemical": "Myclobutanil or mancozeb from pink bud stage, per the label."},
    "Cherry_(including_sour)___Powdery_mildew": {
        "organic": "Improve airflow by pruning; spray neem oil, potassium bicarbonate or sulfur.",
        "chemical": "Myclobutanil or trifloxystrobin fungicides, per the label."},
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "organic": "Rotate crops, bury or remove crop residue, choose resistant hybrids.",
        "chemical": "Strobilurin (e.g. azoxystrobin) or triazole (e.g. propiconazole) fungicide if infection is severe."},
    "Corn_(maize)___Common_rust_": {
        "organic": "Plant resistant hybrids and plant early; remove heavily infected plants.",
        "chemical": "Azoxystrobin or propiconazole only if rust is widespread early in the season."},
    "Corn_(maize)___Northern_Leaf_Blight": {
        "organic": "Rotate crops, manage residue, use resistant hybrids, avoid dense planting.",
        "chemical": "Propiconazole or azoxystrobin fungicide at first symptoms, per the label."},
    "Grape___Black_rot": {
        "organic": "Remove mummified berries and infected leaves, open the canopy for airflow, use copper sprays.",
        "chemical": "Myclobutanil or mancozeb from early shoot growth, per the label."},
    "Grape___Esca_(Black_Measles)": {
        "organic": "No cure. Prune out infected wood in dry weather, disinfect tools, remove badly affected vines.",
        "chemical": "No effective curative chemical; protect fresh pruning cuts with a fungicidal wound sealant."},
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "organic": "Remove infected leaves, improve airflow, spray Bordeaux mixture or copper.",
        "chemical": "Mancozeb or copper oxychloride, per the label."},
    "Orange___Haunglongbing_(Citrus_greening)": {
        "organic": "No cure. Remove and destroy infected trees, control psyllid insects with neem or horticultural oil, plant certified disease-free saplings.",
        "chemical": "No chemical cure; insecticides (e.g. imidacloprid) target the psyllid that spreads it. Report suspected cases to local authorities."},
    "Peach___Bacterial_spot": {
        "organic": "Plant resistant varieties, avoid overhead irrigation, use copper sprays in the dormant season.",
        "chemical": "Copper or oxytetracycline sprays where permitted, per the label."},
    "Pepper,_bell___Bacterial_spot": {
        "organic": "Use certified seed, rotate crops, avoid working in wet plants, spray copper-based products.",
        "chemical": "Copper plus mancozeb sprays, per the label."},
    "Potato___Early_blight": {
        "organic": "Rotate crops, mulch, remove infected lower leaves, spray copper or Bacillus subtilis products.",
        "chemical": "Chlorothalonil, mancozeb or azoxystrobin, per the label."},
    "Potato___Late_blight": {
        "organic": "Act fast: remove and destroy infected plants (do not compost), use certified seed tubers, spray copper preventively.",
        "chemical": "Metalaxyl/mefenoxam, cymoxanil or chlorothalonil fungicides, per the label."},
    "Squash___Powdery_mildew": {
        "organic": "Spray 1 part milk to 9 parts water, potassium bicarbonate, neem oil or sulfur; improve airflow.",
        "chemical": "Myclobutanil or trifloxystrobin, per the label."},
    "Strawberry___Leaf_scorch": {
        "organic": "Remove old infected leaves, avoid overhead watering, space plants well, renovate beds after harvest.",
        "chemical": "Captan or myclobutanil, per the label."},
    "Tomato___Bacterial_spot": {
        "organic": "Use certified seed, rotate crops, avoid handling wet plants, spray copper-based products.",
        "chemical": "Copper plus mancozeb sprays, per the label."},
    "Tomato___Early_blight": {
        "organic": "Mulch, stake plants, remove infected lower leaves, spray copper or Bacillus subtilis.",
        "chemical": "Chlorothalonil or mancozeb, per the label."},
    "Tomato___Late_blight": {
        "organic": "Remove and destroy infected plants, water at the base (not overhead), spray copper preventively.",
        "chemical": "Chlorothalonil, mancozeb or metalaxyl-based fungicides, per the label."},
    "Tomato___Leaf_Mold": {
        "organic": "Improve ventilation, lower humidity, remove infected leaves, use resistant varieties, spray sulfur or copper.",
        "chemical": "Chlorothalonil or mancozeb, per the label."},
    "Tomato___Septoria_leaf_spot": {
        "organic": "Remove infected lower leaves, mulch, rotate crops, spray copper.",
        "chemical": "Chlorothalonil or mancozeb, per the label."},
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "organic": "Spray plants with a strong jet of water, use insecticidal soap or neem oil, release predatory mites.",
        "chemical": "Miticides such as abamectin, per the label. Avoid broad insecticides that kill natural predators."},
    "Tomato___Target_Spot": {
        "organic": "Prune for airflow, rotate crops, remove infected leaves, spray copper.",
        "chemical": "Chlorothalonil or azoxystrobin, per the label."},
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "organic": "No cure. Remove infected plants, control whiteflies (yellow sticky traps, neem oil, insect nets, reflective mulch), plant resistant varieties.",
        "chemical": "No chemical cure for the virus; insecticides against whiteflies can slow its spread."},
    "Tomato___Tomato_mosaic_virus": {
        "organic": "No cure. Remove and destroy infected plants, wash hands and disinfect tools, use certified seed and resistant varieties.",
        "chemical": "No chemical treatment exists for the virus."},
}

HEALTHY_ADVICE = {
    "organic": "No disease detected. Keep up good watering, spacing, crop rotation and field hygiene.",
    "chemical": "No chemical treatment needed.",
}
UNKNOWN_ADVICE = {
    "organic": "No stored advice for this class. Remove affected leaves, avoid overhead watering and improve airflow.",
    "chemical": "Ask a local agriculture expert which product is suitable and legal in your area.",
}


def _normalize(name):
    """Lower-case and strip everything except letters/digits for forgiving matching."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


_TREATMENTS_NORMALIZED = {_normalize(k): v for k, v in TREATMENTS.items()}


def get_treatment(class_name):
    """Return {'organic': ..., 'chemical': ...} advice for a class name."""
    key = _normalize(class_name)
    if key in _TREATMENTS_NORMALIZED:
        return _TREATMENTS_NORMALIZED[key]
    if key.endswith("healthy"):
        return HEALTHY_ADVICE
    return UNKNOWN_ADVICE


def pretty_name(class_name):
    """'Tomato___Late_blight' -> 'Tomato - Late blight'."""
    crop, _, disease = class_name.partition("___")
    crop = crop.replace("_", " ").strip(" ,")
    disease = disease.replace("_", " ").strip()
    return f"{crop} - {disease}" if disease else crop


# ---------------------------------------------------------------------------
# Loading and predicting
# ---------------------------------------------------------------------------
def load_model_and_classes(model_dir):
    """Load the trained Keras model and the class names. Raises FileNotFoundError if missing."""
    model_path = os.path.join(model_dir, MODEL_FILENAME)
    classes_path = os.path.join(model_dir, CLASS_NAMES_FILENAME)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}\n"
                                f"Run train.py first, or pass the right folder with --model_dir.")
    if not os.path.isfile(classes_path):
        raise FileNotFoundError(f"Class names file not found: {classes_path}")

    import tensorflow as tf  # imported here so --help stays fast
    model = tf.keras.models.load_model(model_path)
    with open(classes_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    return model, class_names


def prepare_image(source):
    """
    Turn an image path, an open file, or a PIL image into a (1, 224, 224, 3) array.
    No scaling is done here: the model rescales pixels itself.
    """
    if isinstance(source, Image.Image):
        image = source
    else:
        if isinstance(source, (str, os.PathLike)) and not os.path.isfile(source):
            raise FileNotFoundError(f"Image not found: {source}")
        image = Image.open(source)  # raises UnidentifiedImageError if not an image
    image = image.convert("RGB").resize(IMG_SIZE)
    return np.expand_dims(np.array(image, dtype="float32"), axis=0)


def predict_top_k(model, class_names, source, top_k=3):
    """Return a list of (class_name, confidence_percent) sorted from best to worst."""
    batch = prepare_image(source)
    probabilities = model.predict(batch, verbose=0)[0]
    top_k = min(top_k, len(class_names))
    best = np.argsort(probabilities)[::-1][:top_k]
    return [(class_names[i], float(probabilities[i]) * 100.0) for i in best]


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Predict a plant disease from a leaf photo.")
    parser.add_argument("image", help="Path to the leaf image (jpg/png)")
    parser.add_argument("--model_dir", default="output",
                        help="Folder with the trained model and class_names.json (default: output)")
    args = parser.parse_args()

    try:
        model, class_names = load_model_and_classes(args.model_dir)
        results = predict_top_k(model, class_names, args.image, top_k=3)
    except FileNotFoundError as error:
        sys.exit(f"ERROR: {error}")
    except UnidentifiedImageError:
        sys.exit(f"ERROR: '{args.image}' is not a valid image file.")
    except Exception as error:
        sys.exit(f"ERROR: Something went wrong: {error}")

    print(f"\nImage: {args.image}")
    print("Top 3 predictions:")
    for rank, (name, confidence) in enumerate(results, start=1):
        print(f"  {rank}. {pretty_name(name):<55} {confidence:6.2f}%")

    best_name, best_confidence = results[0]
    if best_confidence < LOW_CONFIDENCE:
        print(f"\nWARNING: Confidence is below {LOW_CONFIDENCE:.0f}%. The result may be wrong. "
              f"Retake the photo (one leaf, good light, plain background) or ask an expert.")

    advice = get_treatment(best_name)
    print(f"\nMost likely: {pretty_name(best_name)}")
    print(f"  Organic option : {advice['organic']}")
    print(f"  Chemical option: {advice['chemical']}")
    print(f"\nNOTE: {VERIFY_NOTE}\n")


if __name__ == "__main__":
    main()
