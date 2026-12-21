import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="Klasifikasi Gambar CIFAR-10", page_icon="🖼️")
st.title("🖼️ Klasifikasi Gambar CIFAR-10")
st.caption("Tugas Besar Part 3 — Implementasi Model Deep Learning")

KELAS_CIFAR10 = [
    "Airplane (Pesawat)",
    "Automobile (Mobil)",
    "Bird (Burung)",
    "Cat (Kucing)",
    "Deer (Rusa)",
    "Dog (Anjing)",
    "Frog (Katak)",
    "Horse (Kuda)",
    "Ship (Kapal)",
    "Truck (Truk)"
]

@st.cache_resource
def muat_model():
    return tf.keras.models.load_model("model_cifar10.h5")

try:
    model = muat_model()
except Exception as e:
    st.error(f"File 'model_cifar10.h5' belum ada atau gagal dimuat: {e}")
    st.stop()

uploaded_file = st.file_uploader("Upload gambar (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Gambar yang di-upload", use_container_width=True)

    if st.button("Prediksi Gambar", type="primary"):
        img_resized = img.resize((96, 96))
        img_array = np.array(img_resized, dtype=np.float32)
        img_batch = np.expand_dims(img_array, axis=0)

        pred = model.predict(img_batch, verbose=0)
        idx_kelas = int(np.argmax(pred[0]))
        confidence = float(np.max(pred[0])) * 100

        st.success(f"Hasil Prediksi: **{KELAS_CIFAR10[idx_kelas]}**")
        st.info(f"Tingkat Keyakinan (Confidence): **{confidence:.2f}%**")
