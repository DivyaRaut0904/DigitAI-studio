"""DigitAI Studio - handwritten digit recognition with Streamlit."""

from datetime import datetime
from io import BytesIO
import hashlib
import json
import base64
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

import config
from handwriting_reader.export_utils import (
    docx_bytes,
    pdf_bytes,
    pdf_supports_text,
    text_and_image_zip,
    text_bytes,
)
from handwriting_reader.image_preprocessing import (
    load_document_image,
    prepare_document_image,
)
from handwriting_reader.language_utils import (
    LANGUAGES,
    extract_single_digit,
    to_devanagari_digits,
)
from handwriting_reader.ocr_engine import (
    HANDWRITING_LANGUAGES,
    MODEL_ID,
    load_gemini_client,
    recognize_page,
)
from handwriting_reader.text_processing import TASKS, improve_text
from predict import load_model, predict
from preprocessing import bytes_to_model_input, pil_to_model_input

try:
    from streamlit_drawable_canvas import st_canvas
except Exception:
    st_canvas = None


st.set_page_config(
    page_title="DigitAI Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&display=swap');
        html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
        .stApp { background: #0B1020; color: #F8FAFC; }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stAppViewContainer"] .main .block-container {
            max-width: 1440px; padding: 1.7rem 2.2rem 3rem;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #11182b 0%, #171b35 100%);
            border-right: 1px solid rgba(124,58,237,.22);
        }
        [data-testid="stSidebar"] * { color: #e8edf7 !important; }
        [data-testid="stSidebarNav"] { display: none; }
        h1,h2,h3,h4,p,label,.stMarkdown { color: #f8fafc; }
        [data-testid="stMetric"] {
            background: #151D32; border: 1px solid rgba(124,58,237,.18);
            border-radius: 18px; padding: 16px;
        }
        [data-testid="stMetric"] label, [data-testid="stMetric"] [data-testid="stMetricLabel"] {
            color: #AAB4CA !important;
        }
        [data-testid="stMetric"] [data-testid="stMetricValue"] { color: #FFFFFF !important; }
        [data-baseweb="radio"] label { border-radius: 12px; padding: 7px 9px; }
        [data-baseweb="radio"] label:hover { background: rgba(124,58,237,.18); }
        .hero {
            border-radius: 24px; padding: 38px 42px; margin-bottom: 18px;
            background: radial-gradient(circle at 85% 20%, rgba(6,182,212,.32), transparent 24%),
                        linear-gradient(135deg,#151D32 0%,#312e81 58%,#7C3AED 100%);
            border: 1px solid rgba(163,230,53,.16);
            box-shadow: 0 18px 50px rgba(0,0,0,.22);
        }
        .hero h1 { font-size: clamp(34px,4vw,54px); margin: 8px 0 12px; }
        .hero p { color:#DDE6F7; max-width:760px; line-height:1.65; }
        .eyebrow { color:#A3E635; text-transform:uppercase; letter-spacing:2px; font-size:12px; font-weight:800; }
        .card {
            background:#151D32; border:1px solid rgba(148,163,184,.14);
            border-radius:18px; padding:20px; height:100%;
        }
        .card h3 { margin-top:0; font-size:18px; }
        .card p { color:#B7C2D6; line-height:1.55; }
        .prediction-card {
            text-align:center; border-radius:22px; padding:28px;
            background:linear-gradient(135deg,#7C3AED,#4F46E5);
            box-shadow:0 16px 36px rgba(124,58,237,.28);
        }
        .prediction-card .digit { font-size:80px; line-height:1; font-weight:800; }
        .prediction-card .confidence { color:#EDE9FE; font-size:18px; }
        .stButton button, [data-testid="stDownloadButton"] button {
            border:0; border-radius:12px; background:linear-gradient(135deg,#7C3AED,#06B6D4);
            color:white; font-weight:800;
        }
        [data-testid="stFileUploader"] section {
            background:#151D32; border:1px dashed rgba(148,163,184,.5); border-radius:14px;
        }
        [data-testid="stDataFrame"] { border-radius:12px; }
        @media (max-width:760px) {
            [data-testid="stAppViewContainer"] .main .block-container { padding:1rem; }
            .hero { padding:28px 22px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
@st.cache_resource(show_spinner=False)
def cached_model():
    return load_model()


@st.cache_resource(show_spinner=False)
def cached_gemini_client(api_key: str):
    return load_gemini_client(api_key)


def configured_gemini_api_key() -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        return api_key
    secrets_file = config.PROJECT_ROOT / ".streamlit" / "secrets.toml"
    if secrets_file.is_file():
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    return ""


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    if config.TEST_METRICS_PATH.exists():
        return json.loads(config.TEST_METRICS_PATH.read_text(encoding="utf-8"))
    return {}


def show_model_warning() -> bool:
    if not config.MODEL_PATH.exists():
        st.error("The CNN model is not trained yet.")
        st.code("python train_model.py\npython evaluate_model.py")
        return False
    return True


def page_home() -> None:
    metrics = load_metrics()
    accuracy = metrics.get("test_accuracy", metrics.get("accuracy"))
    st.markdown(
        """
        <section class="hero">
          <span class="eyebrow">AI Vision Studio</span>
          <h1>DigitAI Studio</h1>
          <p>Turn your handwriting into predictions using Deep Learning.
          Draw or upload a digit and let a Convolutional Neural Network interpret it.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MNIST Images", "70,000")
    c2.metric("Digit Classes", "10")
    c3.metric("Image Size", "28 × 28")
    c4.metric("Model Accuracy", f"{accuracy:.2%}" if accuracy is not None else "Not evaluated")

    st.write("")
    left, right = st.columns([1.15, .85])
    with left:
        st.markdown(
            '<div class="card"><h3>How it works</h3>'
            '<p>Your image is converted to grayscale, centered, resized to 28 × 28, '
            'normalized, and classified by a trained CNN.</p></div>',
            unsafe_allow_html=True,
        )
        st.write("")
        st.info("Best results come from one clear, centered digit on a plain background.")
    with right:
        st.markdown(
            '<div class="card"><h3>Model overview</h3>'
            '<p><strong>Architecture:</strong> CNN<br><strong>Dataset:</strong> MNIST<br>'
            '<strong>Classes:</strong> 0–9<br><strong>Framework:</strong> TensorFlow / Keras</p></div>',
            unsafe_allow_html=True,
        )


def ensure_history() -> None:
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []


def render_prediction(
    model_input: np.ndarray,
    original: np.ndarray,
    source: str,
    marathi_numerals: bool = False,
) -> None:
    if not show_model_warning():
        return
    try:
        with st.spinner("Analyzing your digit..."):
            model = cached_model()
            result = predict(model, model_input)
    except Exception as exc:
        st.error(f"Prediction could not be completed: {exc}")
        return

    ensure_history()
    st.session_state.prediction_history.insert(0, {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "predicted_digit": result["digit"],
        "confidence": result["confidence"] * 100,
        "top_predictions": " | ".join(
            f"{item['digit']}:{item['probability']:.2%}"
            for item in result["top_predictions"]
        ),
    })

    st.subheader("Prediction Results")
    left, center, right = st.columns([1, 1.15, 1.5])
    with left:
        visible_digit = to_devanagari_digits(result["digit"]) if marathi_numerals else str(result["digit"])
        st.markdown(
            f'<div class="prediction-card"><div>Predicted Digit</div>'
            f'<div class="digit">{visible_digit}</div>'
            f'<div class="confidence">{result["confidence"]:.2%} confidence</div></div>',
            unsafe_allow_html=True,
        )
    with center:
        st.caption("Original image")
        st.image(original, clamp=True, use_container_width=True)
    with right:
        st.caption("Processed 28 × 28 input")
        st.image(model_input.reshape(28, 28), width=240, clamp=True)

    status = "High confidence" if result["confidence"] >= 0.75 else "Low confidence"
    if status == "Low confidence":
        st.warning("Low confidence — try a clearer, larger, centered digit.")
    else:
        st.success(status)
    st.caption(f"Prediction time: {result['prediction_time_ms']:.2f} ms")

    chart_col, ranking_col = st.columns([1.7, .75])
    with chart_col:
        probabilities = np.array(result["probabilities"])
        digit_labels = [
            to_devanagari_digits(i) if marathi_numerals else str(i)
            for i in range(10)
        ]
        colors = ["#A3E635" if i == result["digit"] else "#7C3AED" for i in range(10)]
        fig = go.Figure(go.Bar(
            x=digit_labels,
            y=probabilities * 100,
            marker_color=colors,
            text=[f"{value:.1f}% " for value in probabilities * 100],
            textposition="outside",
        ))
        fig.update_layout(
            template="plotly_dark",
            title="Digit Probability Scores",
            xaxis_title="Digit",
            yaxis_title="Probability (%)",
            paper_bgcolor="#0B1020",
            plot_bgcolor="#151D32",
            font={"color": "#F8FAFC"},
            yaxis={"range": [0, max(105, float(probabilities.max()) * 105)]},
            height=390,
        )
        st.plotly_chart(fig, use_container_width=True)
    with ranking_col:
        st.markdown('<div class="card"><h3>Top 3 predictions</h3>', unsafe_allow_html=True)
        for rank, item in enumerate(result["top_predictions"], start=1):
            st.markdown(
                f"<p><strong>{rank}. Digit "
                f"{to_devanagari_digits(item['digit']) if marathi_numerals else item['digit']}</strong>"
                f"<br>{item['probability']:.2%}</p>",
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    processed = (model_input.reshape(28, 28) * 255).astype(np.uint8)
    pil = Image.fromarray(processed, mode="L")
    buffer = BytesIO()
    pil.save(buffer, format="PNG")
    st.download_button(
        "Download processed 28 × 28 image",
        buffer.getvalue(),
        file_name="digitai_processed.png",
        mime="image/png",
    )


def _render_marathi_numeral_result(image: Image.Image, source: str, client) -> None:
    try:
        prepared = prepare_document_image(image)
        with st.spinner("Reading the Marathi handwritten numeral with Gemini..."):
            result = recognize_page(
                client, prepared, language="Marathi", single_numeral=True
            )
    except Exception as exc:
        st.error(f"Marathi numeral recognition could not complete: {exc}")
        return

    raw_text = result["text"]
    predicted = extract_single_digit(raw_text)
    st.session_state.marathi_numeral_result = {
        "text": raw_text,
        "digit": predicted,
        "source": source,
    }
    ensure_history()
    st.session_state.prediction_history.insert(0, {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": f"Marathi OCR — {source}",
        "predicted_digit": predicted if predicted is not None else "Unresolved",
        "confidence": "Not provided",
        "top_predictions": raw_text,
    })


def _clear_marathi_canvas() -> None:
    st.session_state["marathi_canvas_version"] = (
        st.session_state.get("marathi_canvas_version", 0) + 1
    )


def _clear_marathi_numeral_result() -> None:
    st.session_state.pop("marathi_numeral_result", None)


def page_recognition() -> None:
    st.header("Digit Recognition Studio")
    marathi_numerals = st.toggle(
        "Show predictions using Marathi numerals (०–९)",
        value=False,
        help=(
            "This changes the displayed numerals only. The existing CNN was trained "
            "on MNIST digits (0–9), not Devanagari handwritten numeral glyphs."
        ),
    )
    st.caption(
        "Use the Marathi numeral (OCR) tab for handwritten Devanagari numerals; "
        "it uses Gemini. MNIST digit predictions remain local."
    )
    tab_draw, tab_upload, tab_marathi = st.tabs([
        "Draw a digit",
        "Upload an image",
        "Marathi numeral (OCR)",
    ])

    with tab_draw:
        if st_canvas is None:
            st.error("The drawing canvas dependency is unavailable. Use image upload or reinstall requirements.")
        else:
            brush_size = st.slider("Brush size", 8, 40, 18)
            canvas = st_canvas(
                fill_color="rgba(255, 255, 255, 1)",
                stroke_width=brush_size,
                stroke_color="#000000",
                background_color="#FFFFFF",
                width=280,
                height=280,
                drawing_mode="freedraw",
                key="digit_canvas",
                update_streamlit=True,
            )
            predict_draw = st.button("Predict drawing", type="primary")
            if predict_draw:
                if canvas.image_data is None:
                    st.warning("Draw a digit before predicting.")
                else:
                    try:
                        pil = Image.fromarray(canvas.image_data.astype("uint8"), mode="RGBA")
                        model_input, processed = pil_to_model_input(pil)
                        render_prediction(model_input, processed, "Drawing", marathi_numerals)
                    except ValueError as exc:
                        st.warning(str(exc))
                    except Exception as exc:
                        st.error(f"Could not process the drawing: {exc}")

    with tab_upload:
        uploaded = st.file_uploader(
            "Upload a handwritten digit",
            type=["png", "jpg", "jpeg"],
        )
        if uploaded:
            try:
                content = uploaded.getvalue()
                model_input, processed = bytes_to_model_input(content)
                preview = Image.open(BytesIO(content)).convert("RGB")
                st.image(preview, caption="Uploaded image", width=280)
                if st.button("Predict uploaded image", type="primary"):
                    render_prediction(model_input, processed, "Upload", marathi_numerals)
            except ValueError as exc:
                st.warning(str(exc))
            except Exception as exc:
                st.error(f"Could not read the uploaded image: {exc}")

    with tab_marathi:
        st.markdown(
            '<div class="card"><h3>Handwritten Marathi numerals ०–९</h3>'
            '<p>This sends the numeral image to Google Gemini for recognition; it does not use '
            'the MNIST CNN. '
            'It returns a numeral only when the OCR text contains exactly one digit. '
            'Gemini does not provide calibrated digit probabilities. Google may process '
            'free-tier content to improve its products.</p></div>',
            unsafe_allow_html=True,
        )
        numeral_consent = st.checkbox(
            "I agree to send this numeral image to Google Gemini for recognition.",
            key="marathi_gemini_consent",
        )
        api_key = configured_gemini_api_key()
        if not api_key:
            st.info("Set GEMINI_API_KEY or configure .streamlit/secrets.toml to enable Gemini OCR.")
        marathi_draw, marathi_upload = st.tabs(["Draw a Marathi numeral", "Upload one numeral"])
        with marathi_draw:
            if st_canvas is None:
                st.error("The drawing canvas dependency is unavailable.")
            else:
                st.button("Clear Marathi canvas", on_click=_clear_marathi_canvas)
                version = st.session_state.get("marathi_canvas_version", 0)
                marathi_canvas = st_canvas(
                    fill_color="rgba(255,255,255,1)",
                    stroke_width=18,
                    stroke_color="#000000",
                    background_color="#FFFFFF",
                    width=280,
                    height=280,
                    drawing_mode="freedraw",
                    key=f"marathi_digit_canvas_{version}",
                    update_streamlit=True,
                )
                if st.button(
                    "Recognize Marathi drawing",
                    type="primary",
                    disabled=not numeral_consent or not api_key,
                ):
                    try:
                        if marathi_canvas.image_data is None:
                            raise ValueError("Draw one Marathi numeral first.")
                        drawn = Image.fromarray(
                            marathi_canvas.image_data.astype("uint8"), mode="RGBA"
                        )
                        if np.asarray(drawn.convert("L")).std() < 4:
                            raise ValueError("The canvas is empty. Draw one numeral first.")
                        _render_marathi_numeral_result(
                            drawn, "Drawing", cached_gemini_client(api_key)
                        )
                    except ValueError as exc:
                        st.warning(str(exc))
        with marathi_upload:
            marathi_file = st.file_uploader(
                "Upload one clear handwritten Marathi numeral",
                type=["png", "jpg", "jpeg", "webp"],
                key="marathi_numeral_upload",
            )
            if marathi_file is not None:
                try:
                    original = load_document_image(marathi_file.getvalue())
                    st.image(original, caption="Marathi numeral image", width=280)
                    if st.button(
                        "Recognize Marathi image",
                        type="primary",
                        disabled=not numeral_consent or not api_key,
                    ):
                        _render_marathi_numeral_result(
                            original,
                            marathi_file.name,
                            cached_gemini_client(api_key),
                        )
                except ValueError as exc:
                    st.warning(str(exc))

        marathi_result = st.session_state.get("marathi_numeral_result")
        if marathi_result:
            st.divider()
            st.subheader(f"Latest Marathi OCR result · {marathi_result['source']}")
            if marathi_result["digit"] is not None:
                st.success(
                    f"Recognized numeral: {to_devanagari_digits(marathi_result['digit'])} "
                    f"(numeric value {marathi_result['digit']})"
                )
            else:
                st.warning(
                    "The OCR did not return exactly one Marathi numeral. Review the "
                    "text and try a clearer image with one centered digit."
                )
            st.text_area(
                "OCR text (original)",
                value=marathi_result["text"],
                height=100,
                disabled=True,
                key=f"marathi_ocr_result_{hashlib.sha256(marathi_result['text'].encode('utf-8')).hexdigest()}",
            )
            _copy_button(marathi_result["text"], "Copy Marathi OCR text", "marathiresult")
            st.info(
                "Gemini does not provide calibrated per-character probabilities; "
                "no confidence score is shown."
            )
            st.button("Clear Marathi result", on_click=_clear_marathi_numeral_result)

    ensure_history()
    with st.expander("Digit prediction history"):
        history = st.session_state.prediction_history
        if not history:
            st.caption("No digit predictions in this session yet.")
        else:
            st.dataframe(pd.DataFrame(history), use_container_width=True)
            c1, c2 = st.columns(2)
            c1.download_button(
                "Download digit history CSV",
                pd.DataFrame(history).to_csv(index=False).encode("utf-8"),
                "digitai_digit_history.csv",
                "text/csv",
            )
            if c2.button("Clear digit history"):
                st.session_state.prediction_history = []
                st.rerun()


def _copy_button(text: str, button_label: str, key: str) -> None:
    encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
    components.html(
        f"""
        <button id="copy-{key}" style="background:linear-gradient(135deg,#7C3AED,#06B6D4);
          color:white;border:0;border-radius:10px;padding:10px 16px;font-weight:700;cursor:pointer">
          {button_label}
        </button>
        <script>
        document.getElementById("copy-{key}").addEventListener("click", async () => {{
          const bytes = Uint8Array.from(atob("{encoded}"), c => c.charCodeAt(0));
          const value = new TextDecoder().decode(bytes);
          try {{
            await navigator.clipboard.writeText(value);
            document.getElementById("copy-{key}").textContent = "Copied";
          }} catch (error) {{
            const area = document.createElement("textarea");
            area.value = value; document.body.appendChild(area);
            area.select(); document.execCommand("copy"); area.remove();
            document.getElementById("copy-{key}").textContent = "Copied";
          }}
        }});
        </script>
        """,
        height=48,
    )


def _clear_handwriting_upload() -> None:
    st.session_state["handwriting_upload"] = None
    for key in (
        "handwriting_result", "handwriting_improved", "handwriting_original_bytes",
        "handwriting_input_signature", "handwriting_editable_text",
        "handwriting_reopened_history",
    ):
        st.session_state.pop(key, None)


def _use_improved_text() -> None:
    st.session_state["handwriting_editable_text"] = st.session_state.get(
        "handwriting_improved", ""
    )


def _handwriting_history() -> list[dict]:
    if "handwriting_history" not in st.session_state:
        st.session_state.handwriting_history = []
    return st.session_state.handwriting_history


def _reopen_handwriting_history(index: int) -> None:
    item = st.session_state.handwriting_history[index]
    st.session_state["handwriting_result"] = item["text"]
    st.session_state["handwriting_editable_text"] = item["text"]
    st.session_state["handwriting_language"] = item["language"]
    st.session_state["handwriting_improved"] = ""
    st.session_state.pop("handwriting_original_bytes", None)
    st.session_state["handwriting_reopened_history"] = True


def page_handwriting_reader() -> None:
    st.markdown(
        """
        <section class="hero">
          <span class="eyebrow">Multilingual Handwriting OCR</span>
          <h1>Your handwriting. Digitized by AI.</h1>
          <p>Transform handwritten notes into clear, editable digital text in seconds.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="card"><h3>English + Indic handwriting recognition</h3>'
        '<p>Uses Google Gemini for multilingual handwriting recognition. The MNIST digit '
        'CNN is not used for full-page text recognition. Uploaded images are sent to Google '
        'only after you consent and start recognition. Google may use free-tier content to '
        'improve its products; quotas apply, and billing-enabled projects may incur charges. '
        'Do not upload sensitive documents.</p></div>',
        unsafe_allow_html=True,
    )
    st.write("")

    if st.button("Clear image / upload another", on_click=_clear_handwriting_upload):
        pass
    uploaded = st.file_uploader(
        "Drop a notebook page or handwritten document here",
        type=["png", "jpg", "jpeg", "webp"],
        key="handwriting_upload",
        help="PNG, JPG, JPEG, or WEBP; maximum 20 MB.",
    )
    if uploaded is None:
        st.info("Upload a handwritten page to begin. Your image is only kept in this session.")
        _render_handwriting_history()
        return

    original_bytes = uploaded.getvalue()
    try:
        original = load_document_image(original_bytes)
    except ValueError as exc:
        st.error(str(exc))
        return

    c1, c2 = st.columns([1, 1])
    with c1:
        rotation = st.selectbox("Rotate image", [0, 90, 180, 270], format_func=lambda value: f"{value}°")
        use_crop = st.checkbox("Crop page before recognition")
        crop = None
        if use_crop:
            st.caption("Adjust crop edges as percentages of the rotated image.")
            crop_left, crop_right = st.slider("Left / right crop", 0, 45, (0, 0), step=1)
            crop_top, crop_bottom = st.slider("Top / bottom crop", 0, 45, (0, 0), step=1)
            crop = (
                crop_left / 100,
                crop_top / 100,
                1 - crop_right / 100,
                1 - crop_bottom / 100,
            )
        language_options = [
            label
            for label in LANGUAGES
            if label == "Auto Detect" or label in HANDWRITING_LANGUAGES
        ]
        language = st.selectbox("Handwriting language", language_options)
        st.caption(
            "The selected language guides Gemini's transcription prompt; Auto Detect "
            "lets it infer the language. Mixed-language handwriting is experimental."
        )
    signature = hashlib.sha256(
        original_bytes + repr((rotation, crop, language)).encode("utf-8")
    ).hexdigest()
    if st.session_state.get("handwriting_input_signature") != signature:
        for key in (
            "handwriting_result", "handwriting_improved", "handwriting_original_bytes",
            "handwriting_original_name", "handwriting_editable_text",
            "handwriting_reopened_history",
        ):
            st.session_state.pop(key, None)
        st.session_state["handwriting_gemini_consent"] = False
        st.session_state["handwriting_input_signature"] = signature
    try:
        enhanced = prepare_document_image(original, rotation=rotation, crop=crop)
    except ValueError as exc:
        st.error(str(exc))
        return

    with c1:
        st.image(original, caption="Original image", use_container_width=True)
    with c2:
        st.image(enhanced, caption="Enhanced image", use_container_width=True)
        st.caption("Auto orientation · gentle contrast and sharpening · aspect ratio preserved")

    consent = st.checkbox(
        "I agree to send this image to Google Gemini for handwriting recognition.",
        key="handwriting_gemini_consent",
    )
    api_key = configured_gemini_api_key()
    if not api_key:
        st.info("Set GEMINI_API_KEY or configure .streamlit/secrets.toml to enable Gemini OCR.")
    if st.button(
        "Recognize handwriting",
        type="primary",
        use_container_width=True,
        disabled=not consent or not api_key,
    ):
        try:
            with st.spinner("Sending the image to Gemini for transcription..."):
                client = cached_gemini_client(api_key)
                recognition = recognize_page(client, enhanced, language=language)
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state.handwriting_result = recognition["text"]
            st.session_state.handwriting_editable_text = recognition["text"]
            st.session_state.handwriting_original_bytes = original_bytes
            st.session_state.handwriting_original_name = uploaded.name
            st.session_state.handwriting_reopened_history = False
            st.session_state.handwriting_input_signature = signature
            st.session_state.handwriting_language = language
            st.session_state.handwriting_improved = ""
            _handwriting_history().insert(0, {
                "filename": uploaded.name,
                "language": language,
                "text": recognition["text"],
                "timestamp": timestamp,
            })
        except Exception as exc:
            st.error(f"Handwriting recognition could not complete: {exc}")

    recognized = st.session_state.get("handwriting_result")
    if recognized:
        st.divider()
        st.subheader("Original OCR Result")
        st.warning("Some words may not be recognized correctly. Please review the extracted text.")
        if st.session_state.get("handwriting_language") in {"Marathi", "Hindi"}:
            st.markdown(
                '<div class="card" style="font-family:\'Nirmala UI\',\'Noto Sans Devanagari\',sans-serif">'
                '<p>Devanagari text preview is supported. Your installed system/browser font '
                'determines exact glyph rendering.</p></div>',
                unsafe_allow_html=True,
            )
        st.text_area(
            "Original OCR Result (unchanged)",
            value=recognized,
            height=180,
            disabled=True,
            key=(
                "handwriting_original_result_view_"
                + hashlib.sha256((signature + recognized).encode("utf-8")).hexdigest()
            ),
        )
        edited_text = st.text_area(
            "Edit and correct the recognized text",
            key="handwriting_editable_text",
            height=280,
        )
        _copy_button(edited_text, "Copy text", "recognized")

        improved = st.session_state.get("handwriting_improved", "")
        with st.expander("Improve Extracted Text (optional Gemini action)"):
            st.caption(
                "Text improvement is a separate, optional Gemini request. It sends the "
                "edited text to Google; the original OCR result stays unchanged. "
                "Generated edits may be wrong—compare and review them."
            )
            task = st.selectbox("Action", list(TASKS), key="handwriting_task")
            if st.button("Improve text with Gemini", disabled=not api_key):
                try:
                    with st.spinner("Asking Gemini to improve the text..."):
                        st.session_state.handwriting_improved = improve_text(
                            cached_gemini_client(api_key),
                            edited_text,
                            task,
                            MODEL_ID,
                        )
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
            if improved:
                st.markdown("**Improved Text**")
                improved = st.text_area(
                    "Compare and edit the optional improved version",
                    height=220,
                    key="handwriting_improved",
                )
                st.button(
                    "Use improved text in the editable result",
                    on_click=_use_improved_text,
                )
                _copy_button(improved, "Copy improved text", "improved")

        st.subheader("Export")
        output_text = st.session_state.get("handwriting_editable_text", recognized)
        e1, e2, e3, e4 = st.columns(4)
        e1.download_button("Download TXT", text_bytes(output_text), "handwriting.txt", "text/plain")
        e2.download_button("Download DOCX", docx_bytes(output_text), "handwriting.docx",
                           "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        supported, pdf_message = pdf_supports_text(output_text)
        if supported:
            try:
                e3.download_button("Download PDF", pdf_bytes(output_text), "handwriting.pdf", "application/pdf")
            except Exception as exc:
                e3.error(f"PDF export unavailable: {exc}")
        else:
            e3.warning(pdf_message)
        original_for_export = st.session_state.get("handwriting_original_bytes")
        if original_for_export is not None:
            e4.download_button(
                "Text + original image ZIP",
                text_and_image_zip(
                    output_text,
                    original_for_export,
                    st.session_state.get("handwriting_original_name", uploaded.name),
                ),
                "handwriting_with_original.zip",
                "application/zip",
            )
        else:
            e4.caption("Original image is no longer available for this history result.")

    _render_handwriting_history()


def _render_handwriting_history() -> None:
    history = _handwriting_history()
    with st.expander(f"Handwriting recognition history ({len(history)})"):
        if not history:
            st.caption("Previous recognitions in this session will appear here.")
            return
        for index, item in enumerate(history):
            with st.container(border=True):
                st.caption(f"{item['filename']} · {item['language']} · {item['timestamp']}")
                st.text_area(
                    f"Recognized text {index + 1}",
                    value=item["text"],
                    height=120,
                    key=f"history_text_{index}",
                )
                h1, h2 = st.columns(2)
                _copy_button(item["text"], "Copy result", f"history{index}")
                h1.button(
                    "Reopen in editor",
                    key=f"reopen_history_{index}",
                    on_click=_reopen_handwriting_history,
                    args=(index,),
                )
                if h2.button("Delete", key=f"delete_history_{index}"):
                    history.pop(index)
                    st.rerun()
        if st.button("Clear handwriting history"):
            st.session_state.handwriting_history = []
            st.rerun()


def page_performance() -> None:
    st.header("Model Performance")
    metrics = load_metrics()
    if not metrics:
        st.warning("Evaluation results are not available yet.")
        st.code("python train_model.py\npython evaluate_model.py")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test Accuracy", f"{metrics.get('test_accuracy', metrics['accuracy']):.2%}")
    c2.metric("Precision", f"{metrics['precision']:.2%}")
    c3.metric("Recall", f"{metrics['recall']:.2%}")
    c4.metric("F1-score", f"{metrics['f1_score']:.2%}")

    if config.CONFUSION_MATRIX_PATH.exists():
        st.subheader("Confusion Matrix")
        st.image(str(config.CONFUSION_MATRIX_PATH), use_container_width=True)
    if config.TRAINING_PLOT_PATH.exists():
        st.subheader("Training and Validation Curves")
        st.image(str(config.TRAINING_PLOT_PATH), use_container_width=True)
    if config.SAMPLE_PREDICTIONS_PATH.exists():
        st.subheader("Sample Predictions")
        st.image(str(config.SAMPLE_PREDICTIONS_PATH), use_container_width=True)
    if config.CLASSIFICATION_REPORT_PATH.exists():
        with st.expander("Classification report"):
            st.code(config.CLASSIFICATION_REPORT_PATH.read_text(encoding="utf-8"))


def page_about() -> None:
    st.header("AI Information")
    left, right = st.columns([1, 1])
    with left:
        st.markdown(
            '<div class="card"><h3>What is MNIST?</h3>'
            '<p>MNIST contains 70,000 labeled grayscale images of handwritten digits '
            '(0–9). It is widely used to teach and test image classification.</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="card"><h3>What is a CNN?</h3>'
            '<p>A Convolutional Neural Network detects visual patterns such as edges, '
            'curves, and shapes. It learns from examples instead of relying on fixed rules.</p></div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            '<div class="card"><h3>How prediction works</h3>'
            '<p><strong>Convolution</strong> finds local features. <strong>Pooling</strong> '
            'compresses important patterns. <strong>Activation</strong> adds useful nonlinearity.'
            '<br><strong>Softmax</strong> converts the final scores into probabilities for all 10 digits.</p></div>',
            unsafe_allow_html=True,
        )
    st.subheader("CNN architecture")
    architecture = go.Figure(go.Sankey(
        arrangement="snap",
        node={
            "label": [
                "Input\n28×28×1", "Conv2D\n32 filters", "MaxPool",
                "Conv2D\n64 filters", "MaxPool", "Dense\n128", "Softmax\n10 digits",
            ],
            "color": ["#06B6D4", "#7C3AED", "#4338CA", "#7C3AED", "#4338CA", "#06B6D4", "#A3E635"],
            "pad": 22,
            "thickness": 22,
            "line": {"color": "rgba(255,255,255,.25)", "width": 1},
        },
        link={
            "source": [0, 1, 2, 3, 4, 5],
            "target": [1, 2, 3, 4, 5, 6],
            "value": [1, 1, 1, 1, 1, 1],
            "color": ["rgba(124,58,237,.38)"] * 6,
        },
    ))
    architecture.update_layout(
        title="Model architecture (schematic)",
        template="plotly_dark",
        paper_bgcolor="#0B1020",
        plot_bgcolor="#151D32",
        font={"color": "#F8FAFC"},
        height=330,
        margin={"l": 10, "r": 10, "t": 55, "b": 10},
    )
    st.plotly_chart(architecture, use_container_width=True)
    st.caption("Flow shows layer order; it is a schematic and does not display trained parameter values.")
    st.markdown(
        '<div class="card"><h3>Multilingual handwriting</h3>'
        '<p>The Handwriting Reader sends images to Google Gemini separately from the local '
        'digit CNN. The configured Gemini model accepts image input and supports multilingual '
        'text; recognition quality varies by language, handwriting, and image quality. '
        'Review the extracted Unicode text before using or sharing it.</p></div>',
        unsafe_allow_html=True,
    )
    st.write("")
    labels = ["Input Image", "Preprocessing", "CNN", "Feature Extraction", "Classification", "Prediction"]
    cols = st.columns(len(labels))
    for col, label in zip(cols, labels):
        col.markdown(
            f'<div class="card" style="text-align:center"><strong>{label}</strong></div>',
            unsafe_allow_html=True,
        )


def main() -> None:
    inject_styles()
    with st.sidebar:
        st.markdown("## ✦ DigitAI Studio")
        st.caption("Handwritten Digit Recognition")
        page = st.radio(
            "Navigation",
            [
                "Home Dashboard",
                "Digit Recognition Studio",
                "Handwriting Reader",
                "Model Performance",
                "AI Information",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("**Model**")
        st.caption("CNN • TensorFlow / Keras")
        st.markdown("**Dataset**")
        st.caption("MNIST • 70,000 images")
        st.markdown("**Confidence threshold**")
        st.caption("75% high-confidence level")

    if page == "Home Dashboard":
        page_home()
    elif page == "Digit Recognition Studio":
        page_recognition()
    elif page == "Handwriting Reader":
        page_handwriting_reader()
    elif page == "Model Performance":
        page_performance()
    else:
        page_about()


if __name__ == "__main__":
    main()
