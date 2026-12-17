# Computer Vision Portfolio (Streamlit)

Three Computer Vision projects unified into a single **Streamlit** application designed for portability across local environments, **GitHub**, and **Hugging Face Spaces**:

1. **Fashion MNIST Classification** (`fashion_mnist_model.keras`): Classifies `28x28` grayscale clothing/item images across 10 categories.
2. **Fashion Recommendation System** (`VGG16` + `fashion_features.npy` + `fashion_paths.npy`): Extracts L2-normalized visual embeddings with `VGG16` (`weights="imagenet"`, `include_top=False`, `pooling="avg"`) and retrieves top-$N$ visually similar items via matrix-multiplication cosine similarity (`features @ query_feat`) using relative paths.
3. **GTSRB Traffic Sign Classification** (`traffic_sign_cnn_model.keras`): Classifies `48x48` RGB traffic sign images across 43 GTSRB classes using a 3-layer `Conv2D` (`32`, `64`, `128`) CNN (`361,067` parameters, `99.16%` test/validation accuracy).

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py