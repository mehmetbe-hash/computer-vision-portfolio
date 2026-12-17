from pathlib import Path
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

st.set_page_config(
    page_title="Computer Vision Portfolio",
    page_icon="👁️",
    layout="wide",
)

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
CV1_DIR = BASE_DIR / "Computer Vision1-Fashion MNIST Classification with Neural Networks"
CV2_DIR = BASE_DIR / "Computer Vision2-Fashion Recommendation System using Image Features"
CV3_DIR = BASE_DIR / "Computer Vision3- German Traffic Sign Classifier"

FASHION_MNIST_CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

GTSRB_CLASSES = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 metric tons",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 metric tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 metric tons",
}


def resolve_path(filename: str) -> Path:
    for folder in [BASE_DIR, MODELS_DIR, CV1_DIR, CV2_DIR, CV3_DIR]:
        candidate = folder / filename
        if candidate.exists():
            return candidate
    return BASE_DIR / filename


def get_sample_sign_images() -> list[Path]:
    sample_dirs = [
        CV3_DIR / "sample_signs",
        BASE_DIR / "sample_signs",
    ]
    files: list[Path] = []
    for sdir in sample_dirs:
        if sdir.exists():
            for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
                files.extend(sorted(sdir.glob(ext)))
    return files


@st.cache_resource
def load_fashion_mnist_model():
    path = resolve_path("fashion_mnist_model.keras")
    if not path.exists():
        return None
    return tf.keras.models.load_model(path)


@st.cache_resource
def load_traffic_sign_model():
    path = resolve_path("traffic_sign_cnn_model.keras")
    if not path.exists():
        return None
    return tf.keras.models.load_model(path)


@st.cache_resource
def load_vgg16_extractor():
    return VGG16(weights="imagenet", include_top=False, pooling="avg")


@st.cache_data
def load_fashion_artifacts():
    feat_path = resolve_path("fashion_features.npy")
    paths_path = resolve_path("fashion_paths.npy")
    if not feat_path.exists() or not paths_path.exists():
        return None, None
    features = np.load(feat_path)
    raw_paths = np.load(paths_path, allow_pickle=True)
    rel_paths = []
    for p in raw_paths:
        name = Path(str(p)).name
        candidate = CV2_DIR / "women fashion" / name
        rel_paths.append(candidate if candidate.exists() else Path(str(p)))
    return features, rel_paths


def extract_query_feature(img: Image.Image, extractor: VGG16) -> np.ndarray:
    resized = img.convert("RGB").resize((224, 224))
    arr = img_to_array(resized)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    feat = extractor.predict(arr, verbose=0)[0].astype("float32")
    norm = np.linalg.norm(feat)
    if norm > 0:
        feat = feat / norm
    return feat


def render_traffic_sign_prediction(image: Image.Image, model) -> None:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.image(image, caption="Yüklenen İşaret", use_container_width=True)
    with col2:
        resized = image.resize((48, 48))
        x_in = np.array(resized, dtype="float32") / 255.0
        x_in = np.expand_dims(x_in, axis=0)
        probs = model.predict(x_in, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        label = GTSRB_CLASSES.get(pred_idx, f"Class {pred_idx}")
        st.success(f"Tahmin: **Class {pred_idx} — {label}** (Güven: **%{probs[pred_idx] * 100:.2f}**)")
        top_k = np.argsort(probs)[::-1][:5]
        st.bar_chart({
            f"{i}: {GTSRB_CLASSES.get(int(i), int(i))}": float(probs[int(i)])
            for i in top_k
        })


st.title("Computer Vision Portfolio")
st.caption("Fashion MNIST • Fashion Recommendation System • GTSRB Traffic Sign CNN")

project = st.sidebar.selectbox(
    "Select Project",
    [
        "1. Fashion MNIST Classification",
        "2. Fashion Recommendation System",
        "3. GTSRB Traffic Sign Classification",
    ],
)

if project == "1. Fashion MNIST Classification":
    st.header("1. Fashion MNIST Classification")
    model = load_fashion_mnist_model()
    if model is None:
        st.warning("`fashion_mnist_model.keras` bulunamadı.")
    else:
        uploaded = st.file_uploader("Bir giysi/ürün görseli yükleyin", type=["png", "jpg", "jpeg"])
        if uploaded is not None:
            image = Image.open(uploaded)
            col1, col2 = st.columns([1, 2])
            with col1:
                st.image(image, caption="Yüklenen Görsel", use_container_width=True)
            with col2:
                gray = image.convert("L").resize((28, 28))
                x_in = np.array(gray, dtype="float32") / 255.0
                x_in = np.expand_dims(x_in, axis=(0, -1))
                probs = model.predict(x_in, verbose=0)[0]
                pred_idx = int(np.argmax(probs))
                label = FASHION_MNIST_CLASSES[pred_idx] if pred_idx < len(FASHION_MNIST_CLASSES) else str(pred_idx)
                st.success(f"Tahmin: **{label}** (Güven: **%{probs[pred_idx] * 100:.2f}**)")
                top_k = np.argsort(probs)[::-1][:5]
                st.bar_chart({
                    (FASHION_MNIST_CLASSES[i] if i < len(FASHION_MNIST_CLASSES) else str(i)): float(probs[i])
                    for i in top_k
                })

elif project == "2. Fashion Recommendation System":
    st.header("2. Fashion Recommendation System (VGG16 + Cosine Similarity)")
    features, item_paths = load_fashion_artifacts()
    if features is None or item_paths is None:
        st.warning("`fashion_features.npy` ve `fashion_paths.npy` bulunamadı.")
    else:
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norm_features = np.divide(features, norms, out=np.zeros_like(features), where=norms > 0)

        top_n = st.slider("Öneri sayısı", min_value=2, max_value=8, value=4)
        mode = st.radio("Giriş kaynağı", ["Veri setinden görsel seç", "Görsel yükle"], horizontal=True)

        query_img = None
        query_feat = None
        exclude_path = None

        if mode == "Veri setinden görsel seç":
            valid_indices = [i for i, p in enumerate(item_paths) if Path(p).exists()]
            if not valid_indices:
                st.warning("`women fashion/` klasöründeki görseller bulunamadı.")
            else:
                selected_idx = st.selectbox(
                    "Örnek görsel seçin",
                    options=valid_indices,
                    format_func=lambda idx: Path(item_paths[idx]).name,
                )
                query_img = Image.open(item_paths[selected_idx]).convert("RGB")
                query_feat = norm_features[selected_idx]
                exclude_path = Path(item_paths[selected_idx]).resolve()
        else:
            uploaded = st.file_uploader("Bir moda görseli yükleyin", type=["png", "jpg", "jpeg", "webp"])
            if uploaded is not None:
                extractor = load_vgg16_extractor()
                query_img = Image.open(uploaded).convert("RGB")
                query_feat = extract_query_feature(query_img, extractor)

        if query_img is not None and query_feat is not None:
            st.subheader("Sorgu Görseli")
            st.image(query_img, width=220)

            scores = norm_features @ query_feat
            order = np.argsort(scores)[::-1]
            recs = []
            for idx in order:
                cand_path = Path(item_paths[int(idx)])
                if exclude_path is not None and cand_path.resolve() == exclude_path:
                    continue
                if cand_path.exists():
                    recs.append((int(idx), float(scores[int(idx)]), cand_path))
                if len(recs) >= top_n:
                    break

            st.subheader("En Benzer Öneriler")
            cols = st.columns(len(recs) if recs else 1)
            for col, (_, score, rec_path) in zip(cols, recs):
                with col:
                    st.image(Image.open(rec_path), caption=f"{rec_path.name}\nBenzerlik: {score:.3f}", use_container_width=True)

elif project == "3. GTSRB Traffic Sign Classification":
    st.header("3. GTSRB Traffic Sign Classification (CNN)")
    model = load_traffic_sign_model()
    if model is None:
        st.warning("`traffic_sign_cnn_model.keras` bulunamadı.")
    else:
        sample_files = get_sample_sign_images()
        source_options = ["Görsel yükle"] + (["Hazır örnek seç"] if sample_files else [])
        source_mode = st.radio("Görsel kaynağı", source_options, horizontal=True)

        if source_mode == "Hazır örnek seç" and sample_files:
            selected_sample = st.selectbox(
                "Hazır trafik işareti seçin",
                options=sample_files,
                format_func=lambda p: p.name,
            )
            image = Image.open(selected_sample).convert("RGB")
            render_traffic_sign_prediction(image, model)
        else:
            uploaded = st.file_uploader("Bir trafik işareti görseli yükleyin", type=["png", "jpg", "jpeg"])
            if uploaded is not None:
                image = Image.open(uploaded).convert("RGB")
                render_traffic_sign_prediction(image, model)