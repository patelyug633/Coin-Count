from __future__ import annotations

import io

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from src.backend_interface import process_coins


register_heif_opener()


st.set_page_config(
    page_title="Coin Count | Coin scanning, made simple",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def add_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
        :root { --ink: #111111; --muted: #374151; --green: #176b50; --mint: #eaf5ee; }
        html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; color: var(--ink); }
        .stApp { background: #f7f9f6; }
        h1, h2, h3, h4, [data-testid="stTitle"] { color: #111111 !important; }
        p, label, small, [data-testid="stCaptionContainer"], [data-testid="stMarkdownContainer"] { color: #374151; }
        [data-testid="stFileUploader"] small, [data-testid="stFileUploader"] label,
        [data-testid="stFileUploader"] [data-testid="stMarkdownContainer"] { color: #374151 !important; }
        [data-testid="stImage"] figcaption, [data-testid="stImage"] figcaption p { color: #111111 !important; }
        [data-testid="stVerticalBlockBorderWrapper"] { background: #fff; border: 1px solid #e3eae4; border-radius: 22px; padding: 1.25rem; box-shadow: 0 12px 40px rgba(26, 53, 39, .05); }
        [data-testid="stHeader"] { background: transparent; }
        .block-container { max-width: 1120px; padding: 2rem 2rem 4rem; }
        .brand { font-family: 'Manrope', sans-serif; font-weight: 800; font-size: 1.1rem; letter-spacing: -.04em; color: var(--ink); }
        .brand-mark { display:inline-flex; width: 30px; height: 30px; margin-right: 9px; border-radius: 10px; align-items:center; justify-content:center; background:#176b50; color:white; font-size:17px; vertical-align:middle; }
        .eyebrow { color: var(--green); text-transform: uppercase; letter-spacing: .13em; font-size: .72rem; font-weight: 700; margin-bottom: .7rem; }
        h1, h2, h3 { font-family: 'Manrope', sans-serif !important; letter-spacing: -.045em !important; }
        h1 { font-size: clamp(2.6rem, 5vw, 4.25rem) !important; line-height: 1.05 !important; margin-bottom: 1rem !important; }
        .hero-copy { max-width: 550px; color: #374151 !important; font-size: 1.08rem; line-height: 1.7; }
        .hero { padding: .8rem 0 1rem; }
        [data-testid="stFileUploader"] section { border: 1px dashed #b8c9bd; border-radius: 16px; background: #fbfdfb; }
        [data-testid="stFileUploader"] section > div { padding: 1.3rem; }
        .step { color: #374151 !important; font-size: .92rem; line-height: 1.6; }
        .step strong { color: #111111 !important; }
        [data-testid="stMetric"] { background: #fff; border: 1px solid #e3eae4; border-radius: 18px; padding: 1.25rem 1.35rem; box-shadow: 0 8px 24px rgba(26, 53, 39, .04); }
        [data-testid="stMetricLabel"] { color: var(--muted); }
        [data-testid="stMetricValue"] { font-family: 'Manrope', sans-serif; color: var(--green); }
        .result-note { padding: 1rem 1.2rem; background: var(--mint); border-radius: 14px; color: #28523e; }
        .stButton > button[kind="primary"] { background: var(--green); border-color: var(--green); border-radius: 12px; padding: .65rem 1.2rem; font-weight: 700; }
        .stButton > button { border-radius: 12px; }
        .divider { border-top: 1px solid #e5ebe6; margin: 1.8rem 0; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def go_to(page: str) -> None:
    st.session_state.page = page


def render_header() -> None:
    st.markdown('<div class="brand"><span class="brand-mark">¢</span>coin count</div>', unsafe_allow_html=True)
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)


def render_home() -> None:
    left, right = st.columns([1.15, 0.85], gap="large", vertical_alignment="top")
    with left:
        st.markdown(
            '<div class="hero"><div class="eyebrow">A smarter way to count change</div>'
            '<h1>Your coins,<br>counted in seconds.</h1>'
            '<p class="hero-copy">Upload a clear photo of your coins and let Coin Count do the counting. '
            'Keep them spread out on a simple, well-lit background for the best scan.</p></div>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            st.markdown("#### Upload a coin photo")
            uploaded = st.file_uploader(
                "Choose an image",
                type=["jpg", "jpeg", "png", "heic", "heif"],
                key="coin_image_uploader",
                label_visibility="collapsed",
                help="Supported formats: JPG, JPEG, PNG, HEIC, HEIF",
            )
            if uploaded is not None:
                try:
                    image = Image.open(io.BytesIO(uploaded.getvalue()))
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    jpeg_buffer = io.BytesIO()
                    image.save(jpeg_buffer, format="JPEG", quality=95)
                    st.session_state.image_bytes = jpeg_buffer.getvalue()
                    image_np = np.asarray(image, dtype=np.uint8)
                    st.session_state.image_np = image_np
                    st.session_state.upload_name = uploaded.name
                    st.image(image_np, caption=uploaded.name, use_container_width=True)
                except Exception as exc:
                    st.error(
                        "That image could not be opened. Check that HEIC support is "
                        f"installed, then try another file. ({exc})"
                    )
                    st.session_state.pop("image_np", None)
                    st.session_state.pop("image_bytes", None)
            elif "image_np" not in st.session_state:
                st.caption("JPG, JPEG, PNG, or iPhone HEIC · A clear, well-lit photo works best")
            if "image_np" in st.session_state:
                if st.button("Scan Coins", type="primary", use_container_width=True):
                    with st.spinner("Counting your coins…"):
                        try:
                            result = process_coins(st.session_state.image_bytes)
                            st.session_state.scan_result = result
                            go_to("Results")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"The scan could not be completed: {exc}")
    with right:
        st.markdown('<div class="eyebrow">Three easy steps</div>', unsafe_allow_html=True)
        st.markdown('<p class="step"><strong>01 &nbsp; Add your coins</strong><br>Arrange coins in a single layer with a little space between them.</p>', unsafe_allow_html=True)
        st.markdown('<p class="step"><strong>02 &nbsp; Take a photo</strong><br>Use bright, even light and keep the camera directly above.</p>', unsafe_allow_html=True)
        st.markdown('<p class="step"><strong>03 &nbsp; Get your total</strong><br>Scan the image to see the detected count and estimated value.</p>', unsafe_allow_html=True)


def render_results() -> None:
    result = st.session_state.get("scan_result")
    if not result:
        st.info("Upload an image and scan your coins to see the results here.")
        if st.button("Go to Home", type="primary"):
            go_to("Home")
            st.rerun()
        return

    st.markdown('<div class="eyebrow">Your scan is ready</div>', unsafe_allow_html=True)
    st.title("Here’s your total.")
    summary = result["summary_text"]
    coins_detected = result["coins_detected"]
    unknown_count = result["unknown_count"]
    denomination_counts = result["denomination_counts"]
    denomination_totals_cents = result["denomination_totals_cents"]
    total_cost = result["total_cost"]
    metric_col1, metric_col2 = st.columns(2, gap="medium")
    metric_col1.metric("Total Value ($)", f"${total_cost:.2f}")
    metric_col2.metric("Coins Detected", coins_detected)
    st.success(summary)
    st.markdown("<div style='height:1.4rem'></div>", unsafe_allow_html=True)
    image_col, info_col = st.columns([1.3, 0.7], gap="large")
    with image_col:
        st.image(result["annotated_image"], caption="Scanned coin image", use_container_width=True)
    with info_col:
        st.markdown("#### Scan details")
        st.write(f"**Image:** {st.session_state.get('upload_name', 'Uploaded image')}")
        st.write(f"**Coins found:** {coins_detected}")
        st.write(f"**Estimated value:** ${total_cost:.2f}")
        st.write("**Denomination breakdown:**")
        for denomination in ("Penny", "Nickel", "Dime", "Quarter", "Unknown"):
            count = denomination_counts.get(denomination, 0)
            if count:
                subtotal_cents = denomination_totals_cents.get(denomination)
                if subtotal_cents is None:
                    st.write(f"- {denomination}: {count} (excluded from total)")
                else:
                    unit_cents = subtotal_cents // count
                    st.write(
                        f"- {denomination}: {count} × ${unit_cents / 100:.2f} "
                        f"= ${subtotal_cents / 100:.2f}"
                    )
        if unknown_count:
            st.write(f"**Unknown:** {unknown_count} (excluded from the total)")
        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        if st.button("Scan Another Image", type="primary", use_container_width=True):
            for key in (
                "image_np",
                "image_bytes",
                "upload_name",
                "scan_result",
                "coin_image_uploader",
            ):
                st.session_state.pop(key, None)
            go_to("Home")
            st.rerun()


add_styles()
render_header()

if "page" not in st.session_state:
    st.session_state.page = "Home"

if st.session_state.page == "Results":
    render_results()
else:
    render_home()
