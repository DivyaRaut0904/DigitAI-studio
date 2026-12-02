# DigitAI Studio

DigitAI Studio provides two separate handwriting features in a Streamlit app:

1. **Digit Recognition Studio** — a TensorFlow/Keras CNN trained on MNIST predicts one handwritten digit (0–9).
2. **Handwriting Reader** — Google Gemini transcribes English and multilingual handwriting into editable text.

DigitAI's MNIST model is only used for single-digit classification; it is not used as a text OCR model.

## Features

- Draw or upload a single digit and view all ten probability scores.
- Optionally display MNIST predictions in Marathi/Devanagari numerals (०–९), or use the separate Marathi numeral OCR tab to draw/upload a Devanagari numeral.
- Upload handwritten document pages as PNG, JPG, JPEG, or WEBP.
- Rotate/crop images, inspect original and enhanced previews, and preserve extracted line/paragraph breaks.
- Edit, copy, download TXT/DOCX/PDF, or download a ZIP containing text and the original image.
- Keep session-only digit and handwriting history; uploaded images are not stored by the app.
- Optionally improve/translate text with Gemini in a separate request. The original OCR output remains available.
- Review actual MNIST evaluation metrics and charts.

## Project layout

```text
app.py                         Streamlit pages and UI
train_model.py                 MNIST CNN training
evaluate_model.py              Test metrics and evaluation charts
predict.py                     Cached-model inference helpers
preprocessing.py               Single-digit image preprocessing
handwriting_reader/
  ocr_engine.py                Gemini image transcription
  image_preprocessing.py       Safe image load, crop, rotate, and enhancement
  language_utils.py            Language and Devanagari numeral helpers
  text_processing.py           Optional Gemini text-improvement tasks
  export_utils.py              Unicode TXT, DOCX, PDF, and ZIP exports
models/digit_cnn.keras         Trained MNIST model
outputs/                        Evaluation reports and charts
tests/test_handwriting_reader.py Focused preprocessing/export tests
```

## Handwriting recognition and supported languages

The reader uses Google's `google-genai` SDK and the image-capable `gemini-3.5-flash-lite` model. Google currently lists this model as free-tier eligible for text and image input. Availability and free-tier quotas can change; projects with billing enabled may incur paid-tier charges. Check the [model information](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite) and [current pricing](https://ai.google.dev/gemini-api/docs/pricing) before use. The app does not download model weights or require a GPU.

Language selection guides the transcription prompt. The interface offers Auto Detect, English, Marathi, Hindi, Gujarati, Bengali, Tamil, Telugu, Kannada, Malayalam, Odia, Punjabi, Assamese, and Urdu. Gemini is a general multimodal model, not a handwriting-specific recognizer; recognition quality varies by language, handwriting, and image quality. Marathi/Hindi Devanagari output is preserved as Unicode. Mixed-language handwriting is experimental, and OCR can make mistakes. Review all results.

**Cloud and privacy notice:** OCR images are sent to Google only after the user checks the consent box and starts recognition. The optional text-improvement action separately sends the edited text to Gemini. Google states that free-tier content may be used to improve its products. Do not submit confidential or sensitive material unless this use is appropriate for you. The app does not permanently store uploaded images; they are held in the current Streamlit session for preview/export. MNIST digit prediction continues to run locally and does not use Gemini.

## Install on Windows

Python 3.10 or 3.11 is recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Train/evaluate the MNIST digit model when needed:

```powershell
python train_model.py
python evaluate_model.py
```

The dataset downloads from Keras automatically. Training is skipped if `models/digit_cnn.keras` already exists.

## Configure Gemini

1. Create an API key in [Google AI Studio](https://aistudio.google.com/apikey). The free tier has usage quotas and may require project verification.
2. Configure the key using either option below. Never commit or share the key.

   **PowerShell environment variable** (applies to this terminal session):

   ```powershell
   $env:GEMINI_API_KEY = "YOUR_API_KEY"
   ```

   **Streamlit secrets:** create `.streamlit/secrets.toml` in the project root:

   ```toml
   GEMINI_API_KEY = "YOUR_API_KEY"
   ```

   This secrets file is excluded by `.gitignore`.

3. Use **Handwriting Reader** or **Marathi numeral (OCR)**. Check the consent box before submitting an image. If no key is configured, Gemini OCR is disabled with setup guidance.

Run the app:

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Using the application

### Single-digit recognition

Open **Digit Recognition Studio**, draw or upload one MNIST-style digit, then predict. The Marathi numerals toggle localizes the displayed labels/output only. The MNIST model was trained on MNIST digit glyphs, not handwritten Devanagari numeral forms. To recognize a handwritten Marathi numeral, open the **Marathi numeral (OCR)** tab; after configuring Gemini and agreeing to the upload notice, draw/upload one numeral. Gemini does not provide calibrated character probabilities. For notes or multi-line text, use **Handwriting Reader** and choose Marathi.

### Handwriting Reader

Upload a page, optionally rotate/crop it, select Auto Detect or a language, and check the consent box before selecting **Recognize handwriting**. The image is sent to Google Gemini. Review and edit the OCR output, then copy/export it as required. Recognition history stays in the browser session. Optional spelling/grammar correction, formatting, summarization, and translation use a separate Gemini text request. The original OCR result remains available; compare the improved version before adopting it.

## Exports and Devanagari fonts

TXT and DOCX exports preserve Unicode. Devanagari PDF output is rasterized with a supported Nirmala UI/Noto Sans Devanagari font and Pillow text shaping (libraqm) so conjuncts render correctly; it is visually readable but not searchable/selectable text. If the required font/shaping support is missing—or the output mixes unsupported scripts—the app disables that PDF export with a clear message instead of knowingly creating broken glyphs. PDF export for Latin-script text remains available.

## Evaluation and artifacts

Run `python evaluate_model.py` to generate real digit metrics in `outputs/evaluation_metrics.json`, the classification report, confusion matrix, training curves, and sample predictions. No handwriting accuracy guarantee is made; recognition quality varies and results require human review.

## Streamlit Community Cloud

Digit recognition can be deployed with the trained `models/digit_cnn.keras` file and `requirements.txt`. Handwriting OCR requires a Gemini API key and network access. For hosted deployments, configure `GEMINI_API_KEY` through the platform's secret manager; never expose it in source code or client-side output. Review Google's current free-tier quotas and data-use terms before deployment.
