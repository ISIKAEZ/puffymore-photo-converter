import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import cv2
import math
from io import BytesIO

st.set_page_config(page_title="Puffy More Photo Converter", layout="wide")

STITCH_PER_BALL = 700

st.title("Puffy More Photo Converter")
st.write("V0.2 - Optimizer + Pixel Grid + Yumak Hesabı")

uploaded_file = st.file_uploader("Fotoğraf yükle", type=["jpg", "jpeg", "png"])

def puffy_smart_optimizer(image):
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    image = ImageOps.fit(image, (300, 500), method=Image.Resampling.LANCZOS)

    img = np.array(image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    enhanced = cv2.convertScaleAbs(enhanced, alpha=1.45, beta=30)
    blur = cv2.GaussianBlur(enhanced, (3, 3), 0)

    bw = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        7
    )

    return Image.fromarray(bw)

def make_pattern(bw_image, grid_w, grid_h):
    small = bw_image.resize((grid_w, grid_h), Image.Resampling.LANCZOS)
    arr = np.array(small.convert("L"))
    binary = np.where(arr > 127, 255, 0).astype(np.uint8)
    return Image.fromarray(binary)

def make_grid_preview(pattern, cell_size=8):
    arr = np.array(pattern)
    h, w = arr.shape

    enlarged = pattern.resize((w * cell_size, h * cell_size), Image.Resampling.NEAREST)
    rgb = enlarged.convert("RGB")
    img_np = np.array(rgb)

    for x in range(0, w * cell_size, cell_size):
        img_np[:, x:x+1] = [180, 180, 180]

    for y in range(0, h * cell_size, cell_size):
        img_np[y:y+1, :] = [180, 180, 180]

    return Image.fromarray(img_np)

if uploaded_file is not None:
    original = Image.open(uploaded_file)
    optimized = puffy_smart_optimizer(original)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Orijinal Fotoğraf")
        st.image(original, use_container_width=True)

    with col2:
        st.subheader("Puffy Smart Optimizer Sonucu")
        st.image(optimized, use_container_width=True)

    st.divider()

    st.subheader("Ürün Ölçüsü ve Detay Seviyesi")

    st.subheader("Ürün Ölçüsü")

    width_cm = st.slider("Ürün eni / cm", 50, 200, 110)
    height_cm = st.slider("Ürün boyu / cm", 50, 250, 150)

    # Alize Puffy More gerçek ölçü standardı
    # En: 10 cm = 7 kutucuk
    # Boy: 10 cm = 6 kutucuk

    grid_w = max(20, round(width_cm * 0.7))
    grid_h = max(20, round(height_cm * 0.6))

    total_stitches = grid_w * grid_h
    needed_balls = math.ceil(total_stitches / STITCH_PER_BALL)

    st.subheader("Hesaplama Sonucu")

    st.write(f"Şablon ölçüsü: **{grid_w} × {grid_h} kare / ilmek**")
    st.write(f"Toplam kare / ilmek: **{total_stitches}**")
    st.write(f"Tahmini Alize Puffy More ihtiyacı: **{needed_balls} yumak**")

    pattern = make_pattern(optimized, grid_w, grid_h)
    grid_preview = make_grid_preview(pattern, cell_size=8)

    st.subheader("Pixel Grid Önizleme")
    st.image(grid_preview, use_container_width=True)

    png_buffer = BytesIO()
    grid_preview.save(png_buffer, format="PNG")

    st.download_button(
        label="Grid PNG indir",
        data=png_buffer.getvalue(),
        file_name="puffy_more_grid.png",
        mime="image/png"
    )

    opt_buffer = BytesIO()
    optimized.save(opt_buffer, format="PNG")

    st.download_button(
        label="Optimize 300x500 PNG indir",
        data=opt_buffer.getvalue(),
        file_name="puffy_smart_optimizer_300x500.png",
        mime="image/png"
    )

else:
    st.info("Başlamak için bir fotoğraf yükleyin.")