import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from PIL import Image

# ============================
# Load model and metadata
# ============================

@st.cache_resource
def load_cifar10_model():
    model = load_model("cifar10_cnn_model.h5")
    return model

@st.cache_resource
def load_metadata():
    metadata = joblib.load("cifar10_metadata.pkl")
    return metadata

model = load_cifar10_model()
metadata = load_metadata()

class_names = metadata.get("class_names", [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
])
input_shape = metadata.get("input_shape", (32, 32, 3))

# ============================
# Helper: preprocess image
# ============================

def preprocess_image(img: Image.Image):
    """
    Converts PIL image to a normalized numpy array of shape (1, 32, 32, 3)
    just like the CIFAR-10 training data.
    """
    # Ensure RGB
    img = img.convert("RGB")
    # Resize to CIFAR-10 size
    img = img.resize((input_shape[1], input_shape[0]))  # (32, 32)
    # Convert to array and normalize
    img_array = np.array(img).astype("float32") / 255.0
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)  # (1, 32, 32, 3)
    return img_array

# ============================
# Streamlit UI
# ============================

st.title("CIFAR-10 Image Classifier")
st.write("Upload an image (any small object / animal / vehicle etc.) and the model will try to classify it into one of the CIFAR-10 classes.")

st.sidebar.header("About")
st.sidebar.write("This app uses a CNN trained on the CIFAR-10 dataset with Keras.")

uploaded_file = st.file_uploader(
    "Upload an image (PNG/JPG/JPEG)",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    # Show image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("Predict"):
        # Preprocess
        img_batch = preprocess_image(image)

        # Predict
        preds = model.predict(img_batch)
        probs = preds[0]
        pred_idx = np.argmax(probs)
        pred_class = class_names[pred_idx]

        st.subheader(f"Predicted Class: **{pred_class}**")

        # Show probabilities (Top-3)
        top_k = 3
        top_indices = probs.argsort()[-top_k:][::-1]

        st.write("Top Predictions:")
        for i in top_indices:
            st.write(f"- {class_names[i]}: {probs[i]*100:.2f}%")

else:
    st.info("Please upload an image to begin.")
