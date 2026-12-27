
# LOAD TRAINED MODEL FROM HUGGING FACE
from huggingface_hub import hf_hub_download

@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id="NeuroSmartSystems/brain-tumor-model",
        filename="best_brain_tumor_model (2).keras"
    )

    return tf.keras.models.load_model(
        model_path,
        compile=False
    )

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()
