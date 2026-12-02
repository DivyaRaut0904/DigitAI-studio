"""Google Gemini integration for multilingual handwriting recognition."""

from io import BytesIO
from typing import Any


MODEL_ID = "gemini-3.5-flash-lite"
HANDWRITING_LANGUAGES = (
    "English", "Marathi", "Hindi", "Gujarati", "Bengali", "Tamil",
    "Telugu", "Kannada", "Malayalam", "Odia", "Punjabi", "Assamese", "Urdu",
)


def load_gemini_client(api_key: str) -> Any:
    if not api_key or not api_key.strip():
        raise RuntimeError(
            "Gemini API key is missing. Set GEMINI_API_KEY or add it to "
            ".streamlit/secrets.toml."
        )
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "Gemini support needs the google-genai package. Install project requirements."
        ) from exc
    try:
        return genai.Client(api_key=api_key.strip())
    except Exception as exc:
        raise RuntimeError(f"Could not initialize the Gemini client: {exc}") from exc


def _transcription_prompt(language: str, single_numeral: bool) -> str:
    language_instruction = (
        "Detect the language and script from the handwriting."
        if language == "Auto Detect"
        else f"The expected handwriting language is {language}; preserve its original script."
    )
    if single_numeral:
        return (
            "Read this image as exactly one handwritten Marathi/Devanagari numeral. "
            "Return only the single numeral glyph in Devanagari if legible; do not add "
            "a label, explanation, or punctuation. If it is not clearly one numeral, "
            "return [unclear]."
        )
    return (
        "Transcribe the handwritten content in this image faithfully. "
        f"{language_instruction} Preserve the original language, Unicode script, "
        "line breaks, paragraph breaks, and punctuation. Do not translate, summarize, "
        "correct, or invent words. Mark genuinely unreadable words as [unclear]. "
        "Return only the transcription, with no introduction or commentary."
    )


def recognize_page(
    client: Any,
    image,
    language: str = "Auto Detect",
    single_numeral: bool = False,
) -> dict:
    """Transcribe a prepared image through Gemini without persisting it locally."""
    image_buffer = BytesIO()
    image.save(image_buffer, format="PNG")
    image_data = image_buffer.getvalue()
    try:
        from google.genai import types

        response = client.models.generate_content(
            model=MODEL_ID,
            contents=[
                _transcription_prompt(language, single_numeral),
                types.Part.from_bytes(data=image_data, mime_type="image/png"),
            ],
        )
    except Exception as exc:
        detail = str(exc)
        if "429" in detail or "RESOURCE_EXHAUSTED" in detail.upper():
            raise RuntimeError(
                "Gemini's free-tier request limit was reached. Wait for the quota to "
                "reset or review the limits for your Google AI Studio project."
            ) from exc
        raise RuntimeError(f"Gemini handwriting recognition failed: {detail}") from exc

    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise ValueError(
            "Gemini returned no readable text. Try a sharper, well-lit image."
        )
    return {"text": text.strip()}
