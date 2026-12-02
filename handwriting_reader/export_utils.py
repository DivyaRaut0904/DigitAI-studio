"""Unicode-preserving text, DOCX, PDF, and image-bundle exports."""

from io import BytesIO
from pathlib import Path
import os
import zipfile

from docx import Document
from PIL import features


def text_bytes(text: str) -> bytes:
    return text.encode("utf-8")


def docx_bytes(text: str) -> bytes:
    document = Document()
    for line in text.splitlines() or [""]:
        document.add_paragraph(line)
    output = BytesIO()
    document.save(output)
    return output.getvalue()


def _devanagari_font_path() -> Path | None:
    candidates = [
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "Nirmala.ttf",
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "Nirmala.ttc",
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "NirmalaS.ttf",
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "mangal.ttf",
        Path("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansDevanagariUI-Regular.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.ttf"),
    ]
    return next((path for path in candidates if path.is_file()), None)


def pdf_supports_text(text: str) -> tuple[bool, str]:
    devanagari = any("\u0900" <= char <= "\u097f" for char in text)
    non_ascii = any(ord(char) > 127 for char in text)
    if not non_ascii:
        return True, ""
    has_other_non_latin_script = any(
        ord(char) > 127
        and not "\u0900" <= char <= "\u097f"
        and (char.isalpha() or char.isdigit())
        for char in text
    )
    if not devanagari or has_other_non_latin_script:
        return False, (
            "PDF export for this text's non-Latin script combination is not enabled "
            "because all required shaping fonts are not available. DOCX and UTF-8 TXT "
            "exports remain available."
        )
    font = _devanagari_font_path()
    if font is None:
        return False, (
            "PDF export for Devanagari is disabled because no Devanagari font was "
            "found. Install Nirmala UI or Noto Sans Devanagari and retry; DOCX/TXT "
            "exports remain fully available."
        )
    try:
        if not features.check_feature("raqm"):
            raise RuntimeError("Pillow was built without RAQM shaping support.")
    except (AttributeError, RuntimeError) as exc:
        return False, (
            "This environment cannot shape Devanagari text for PDF. Install a "
            "Pillow build with libraqm support. DOCX/TXT exports remain available. "
            f"Details: {exc}"
        )
    return True, ""


def pdf_bytes(text: str) -> bytes:
    supported, message = pdf_supports_text(text)
    if not supported:
        raise RuntimeError(message)

    from PIL import Image, ImageDraw, ImageFont
    if not any("\u0900" <= char <= "\u097f" for char in text):
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Preformatted, SimpleDocTemplate, Spacer

        output = BytesIO()
        doc = SimpleDocTemplate(output, pagesize=A4)
        style = getSampleStyleSheet()["Code"]
        style.fontName = "Helvetica"
        story = [Preformatted(text, style), Spacer(1, 8)]
        doc.build(story)
        return output.getvalue()

    font_path = _devanagari_font_path()
    if font_path is None:
        raise RuntimeError(pdf_supports_text(text)[1])

    page_width, page_height = 1240, 1754
    margin, font_size, line_gap = 90, 34, 20
    font = ImageFont.truetype(str(font_path), font_size, layout_engine=ImageFont.Layout.RAQM)
    pages = []
    image = Image.new("RGB", (page_width, page_height), "white")
    draw = ImageDraw.Draw(image)
    y = margin
    max_width = page_width - 2 * margin

    def new_page():
        nonlocal image, draw, y
        pages.append(image)
        image = Image.new("RGB", (page_width, page_height), "white")
        draw = ImageDraw.Draw(image)
        y = margin

    for paragraph in text.splitlines() or [""]:
        words = paragraph.split()
        lines, current = [], ""
        if not words:
            lines = [""]
        for word in words:
            candidate = f"{current} {word}".strip()
            if current and draw.textlength(candidate, font=font, direction="ltr", language="mr") > max_width:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        for line in lines:
            if y + font_size + line_gap > page_height - margin:
                new_page()
            draw.text(
                (margin, y), line, font=font, fill="black",
                direction="ltr", language="mr",
            )
            y += font_size + line_gap
        y += line_gap
    pages.append(image)
    output = BytesIO()
    pages[0].save(output, format="PDF", save_all=True, append_images=pages[1:], resolution=150)
    return output.getvalue()


def text_and_image_zip(text: str, image_bytes: bytes, filename: str) -> bytes:
    output = BytesIO()
    image_name = Path(filename).name or "uploaded_image"
    suffix = Path(image_name).suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
        suffix = ".png"
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("recognized_text.txt", text_bytes(text))
        archive.writestr(f"original_image{suffix}", image_bytes)
    return output.getvalue()
