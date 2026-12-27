
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd

from PIL import Image
from datetime import datetime
from huggingface_hub import hf_hub_download


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NeuroScan AI",
    page_icon="🧠",
    layout="wide"
)


# ==========================================
# CUSTOM DASHBOARD DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #f8fafc;
}

[data-testid="stSidebar"] {
    background-color: #111c30;
}

.block-container {
    padding: 2rem 3rem;
}

h1, h2, h3 {
    color: #f8fafc !important;
}

p, label {
    color: #cbd5e1 !important;
}

div[data-testid="stMetric"] {
    background: #17243a;
    border: 1px solid #293b55;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stMetricValue"] {
    color: #38bdf8;
}

.stButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    height: 45px;
    font-weight: bold;
    width: 100%;
}

hr {
    border-color: #263750;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL FROM HUGGING FACE
# ==========================================

@st.cache_resource
def load_model():

    model_path = hf_hub_download(
        repo_id="NeuroSmartSystems/brain-tumor-model",
        filename="best_brain_tumor_model (2).keras"
    )

    loaded_model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    return loaded_model


try:
    with st.spinner("Loading AI model..."):
        model = load_model()

except Exception as e:
    st.error("Unable to load the AI model.")
    st.error(str(e))
    st.info(
        "Please check the Hugging Face repository "
        "and model filename."
    )
    st.stop()


# ==========================================
# MODEL CLASSES
# ==========================================

classes = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

labels = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary"
}


# ==========================================
# SESSION DATA
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "result" not in st.session_state:
    st.session_state.result = None


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🧠 NeuroScan AI")

    st.caption("BRAIN MRI ANALYSIS SYSTEM")

    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "Dashboard",
            "Scan History",
            "About Project"
        ]
    )

    st.divider()

    st.subheader("SYSTEM STATUS")

    st.success("AI Model Connected")

    st.caption("Model: CNN")
    st.caption("Input: 128 × 128")
    st.caption("Output: 4 Classes")


# ==========================================
# DASHBOARD PAGE
# ==========================================

if page == "Dashboard":

    st.title("🧠 Brain Tumor Detection")

    st.caption(
        "AI-powered Brain MRI Image Classification System"
    )

    st.divider()

    # TOP METRICS

    c1, c2, c3 = st.columns(3)

    c1.metric("Model Status", "Online")
    c2.metric("Tumor Classes", "4")
    c3.metric(
        "Total Scans",
        len(st.session_state.history)
    )

    st.divider()

    left, right = st.columns(
        [1.15, 0.85],
        gap="large"
    )

    # IMAGE UPLOAD

    with left:

        st.subheader("📤 MRI Image Upload")

        uploaded = st.file_uploader(
            "Upload Brain MRI Image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded is not None:

            try:

                image = Image.open(
                    uploaded
                ).convert("RGB")

                st.image(
                    image,
                    caption="Uploaded Brain MRI",
                    use_container_width=True
                )

                if st.button("🔍 ANALYSE MRI IMAGE"):

                    with st.spinner(
                        "Analysing MRI Image..."
                    ):

                        resized = image.resize(
                            (128, 128)
                        )

                        arr = np.array(
                            resized,
                            dtype=np.float32
                        )

                        arr = np.expand_dims(
                            arr,
                            axis=0
                        )

                        # Model includes its own
                        # Rescaling layer (1/255).
                        prediction = model.predict(
                            arr,
                            verbose=0
                        )[0]

                        idx = int(
                            np.argmax(prediction)
                        )

                        confidence = float(
                            prediction[idx]
                        ) * 100

                        result = {
                            "class": labels[classes[idx]],
                            "confidence": confidence,
                            "probabilities": prediction.tolist(),
                            "time": datetime.now().strftime(
                                "%d-%m-%Y %H:%M:%S"
                            )
                        }

                        st.session_state.result = result

                        st.session_state.history.insert(
                            0,
                            {
                                "Date & Time": result["time"],
                                "Prediction": result["class"],
                                "Confidence": f"{confidence:.2f}%"
                            }
                        )

            except Exception as e:

                st.error(
                    f"Image processing error: {e}"
                )

        else:

            st.info(
                "Upload an MRI image to start analysis."
            )

    # PREDICTION RESULT

    with right:

        st.subheader("📊 AI Analysis Result")

        result = st.session_state.result

        if result is not None:

            st.markdown("### Predicted Category")

            st.markdown(
                f"""
                <div style="
                    background:#17243a;
                    padding:25px;
                    border-radius:12px;
                    border:1px solid #293b55;
                ">
                    <h2 style="color:#38bdf8;">
                        {result['class']}
                    </h2>
                    <p>Classification result from CNN model</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write("")

            st.metric(
                "Prediction Confidence",
                f"{result['confidence']:.2f}%"
            )

            st.progress(
                min(
                    1.0,
                    max(
                        0.0,
                        result["confidence"] / 100
                    )
                )
            )

            st.markdown("### Class Probability")

            chart = pd.DataFrame({
                "Class": [
                    labels[c] for c in classes
                ],
                "Probability (%)": [
                    p * 100
                    for p in result["probabilities"]
                ]
            }).set_index("Class")

            st.bar_chart(chart)

            st.caption(
                f"Analysis time: {result['time']}"
            )

        else:

            st.info(
                "Prediction results will appear here "
                "after analysing an MRI image."
            )

    st.divider()

    st.caption(
        "Educational prototype only. "
        "Not validated for clinical diagnosis."
    )


# ==========================================
# SCAN HISTORY PAGE
# ==========================================

elif page == "Scan History":

    st.title("📋 Scan History")

    st.caption(
        "Predictions made during the current session"
    )

    if st.session_state.history:

        df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        if st.button("Clear History"):

            st.session_state.history = []
            st.session_state.result = None

            st.rerun()

    else:

        st.info(
            "No scan records available yet."
        )


# ==========================================
# ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    st.title("About NeuroScan AI")

    st.markdown("""
    ### AI-Based Brain Tumor Detection System

    This project uses a Convolutional Neural Network
    (CNN) to classify brain MRI images into four categories.

    ### Supported Categories

    1. Glioma
    2. Meningioma
    3. No Tumor
    4. Pituitary

    ### System Workflow

    Brain MRI Image → Preprocessing → CNN Model
    → Classification → Confidence Score

    ### Model Details

    - Image size: 128 × 128
    - Number of classes: 4
    - Model: Trained CNN
    - Framework: TensorFlow / Keras
    - Deployment: Streamlit Cloud
    - Model storage: Hugging Face
    """)

    st.warning(
        "This is an academic demonstration. "
        "It is not a clinically validated medical "
        "diagnostic tool."
    )
