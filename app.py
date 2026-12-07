"""
app.py - Simple Streamlit web app for the AI-Based Crop Disease Detector.

Run with:
    streamlit run app.py

Farmers can upload a leaf photo (or take one with the phone camera) and get the
predicted disease, confidence and treatment advice. Once the model is trained, the
app runs fully offline on your own computer/laptop (no internet needed).
"""

import streamlit as st
from PIL import Image, UnidentifiedImageError

import predict as detector  # reuses the model loading, prediction and advice code

st.set_page_config(page_title="Crop Disease Detector", page_icon="🌿")


@st.cache_resource(show_spinner="Loading model...")
def get_model(model_dir):
    """Load the model once and reuse it for every prediction."""
    return detector.load_model_and_classes(model_dir)


st.title("🌿 AI-Based Crop Disease Detector")
st.write("Take or upload a clear photo of **one leaf** to find out what disease it may have.")

model_dir = st.sidebar.text_input("Model folder", value="output")
st.sidebar.caption("The folder created by train.py (contains the .keras model and class_names.json).")

# Load the model, and stop with a friendly message if it is missing.
try:
    model, class_names = get_model(model_dir)
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()

tab_upload, tab_camera = st.tabs(["📁 Upload photo", "📷 Use camera"])
with tab_upload:
    uploaded = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])
with tab_camera:
    captured = st.camera_input("Take a photo of the leaf")

source = captured or uploaded  # camera photo wins if both are present

if source is not None:
    try:
        image = Image.open(source)
        image.load()  # forces the file to be read so broken images fail here
    except (UnidentifiedImageError, OSError):
        st.error("That file could not be read as an image. Please try another photo.")
        st.stop()

    st.image(image, caption="Your photo", use_container_width=True)

    with st.spinner("Analysing leaf..."):
        try:
            results = detector.predict_top_k(model, class_names, image, top_k=3)
        except Exception as error:
            st.error(f"Prediction failed: {error}")
            st.stop()

    best_name, best_confidence = results[0]
    st.subheader(f"Most likely: {detector.pretty_name(best_name)}")
    st.metric("Confidence", f"{best_confidence:.1f}%")
    st.progress(min(int(best_confidence), 100))

    if best_confidence < detector.LOW_CONFIDENCE:
        st.warning(f"Confidence is below {detector.LOW_CONFIDENCE:.0f}%, so this result may be "
                   f"wrong. Retake the photo (one leaf, good light, plain background) or ask an expert.")

    st.write("**Other possibilities:**")
    for name, confidence in results[1:]:
        st.write(f"- {detector.pretty_name(name)}: {confidence:.1f}%")

    advice = detector.get_treatment(best_name)
    st.subheader("Suggested treatment")
    st.success(f"**Organic option:** {advice['organic']}")
    st.info(f"**Chemical option:** {advice['chemical']}")
    st.caption(detector.VERIFY_NOTE)
