"""Optional text assistance through the configured Gemini model."""

from typing import Any


MAX_TEXT_LENGTH = 20_000

TASKS = {
    "Correct spelling and grammar": (
        "Correct spelling and grammar while preserving the original meaning, "
        "language, names, and facts. Return only the revised text."
    ),
    "Format as clean notes": (
        "Format the supplied text into clear notes and paragraphs. Preserve all facts "
        "and the original language. Do not add information. Return only the result."
    ),
    "Summarize": (
        "Summarize the supplied text in its original language. Do not add facts. "
        "Return only the summary."
    ),
    "Translate Marathi to English": (
        "Translate the Marathi text into English faithfully. Keep names and numbers. "
        "If a phrase is unclear, mark it [unclear]. Return only the translation."
    ),
    "Translate English to Marathi": (
        "Translate the English text into Marathi (Devanagari) faithfully. Keep names "
        "and numbers. Return only the translation."
    ),
    "Translate Hindi to English": (
        "Translate the Hindi text into English faithfully. Keep names and numbers. "
        "If a phrase is unclear, mark it [unclear]. Return only the translation."
    ),
}


def improve_text(client: Any, text: str, task: str, model_id: str) -> str:
    if task not in TASKS:
        raise ValueError("Choose one of the supported text-improvement actions.")
    if not text.strip():
        raise ValueError("There is no recognized text to improve.")
    if len(text) > MAX_TEXT_LENGTH:
        raise ValueError("Text assistance is limited to 20,000 characters per request.")
    prompt = (
        f"{TASKS[task]}\n\n"
        "The text below is OCR output and may contain recognition errors. "
        "Do not invent uncertain content; mark it [unclear].\n\n"
        f"{text}"
    )
    try:
        response = client.models.generate_content(model=model_id, contents=prompt)
    except Exception as exc:
        raise RuntimeError(f"Gemini text improvement failed: {exc}") from exc
    improved = getattr(response, "text", None)
    if not isinstance(improved, str) or not improved.strip():
        raise RuntimeError("Gemini returned no improved text.")
    return improved.strip()
