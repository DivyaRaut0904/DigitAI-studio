import io
import unittest
import zipfile
from types import SimpleNamespace

from docx import Document
from PIL import Image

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
    to_latin_digits,
)
from handwriting_reader.ocr_engine import (
    MODEL_ID,
    load_gemini_client,
    recognize_page,
)
from handwriting_reader.text_processing import improve_text


class HandwritingReaderTests(unittest.TestCase):
    def test_marathi_digit_localization_round_trips(self):
        localized = to_devanagari_digits("Digit 0123456789")
        self.assertEqual(localized, "Digit ०१२३४५६७८९")
        self.assertEqual(to_latin_digits(localized), "Digit 0123456789")

    def test_available_handwriting_languages_include_requested_scripts(self):
        self.assertEqual(LANGUAGES["Marathi"], "mr")
        self.assertEqual(LANGUAGES["Hindi"], "hi")
        self.assertEqual(LANGUAGES["English"], "en")

    def test_single_marathi_numeral_extraction_rejects_prose_and_numbers(self):
        self.assertEqual(extract_single_digit("**७।**"), "7")
        self.assertEqual(extract_single_digit(" ० "), "0")
        self.assertIsNone(extract_single_digit("७८"))
        self.assertIsNone(extract_single_digit("अंक ७"))

    def test_document_preprocessing_rotation_crop_and_limits(self):
        image = Image.new("RGB", (240, 160), "white")
        image_bytes = io.BytesIO()
        image.save(image_bytes, format="PNG")

        loaded = load_document_image(image_bytes.getvalue())
        prepared = prepare_document_image(
            loaded, rotation=90, crop=(0.1, 0.1, 0.9, 0.9)
        )
        self.assertEqual(prepared.size, (128, 192))
        with self.assertRaises(ValueError):
            load_document_image(b"")
        with self.assertRaises(ValueError):
            prepare_document_image(loaded, rotation=45)

    def test_exports_preserve_unicode_text(self):
        text = "नमस्कार, मराठी १२३\nEnglish line"
        self.assertEqual(text_bytes(text).decode("utf-8"), text)
        document = Document(io.BytesIO(docx_bytes(text)))
        self.assertEqual("\n".join(paragraph.text for paragraph in document.paragraphs), text)

        bundle = zipfile.ZipFile(io.BytesIO(text_and_image_zip(text, b"image", "page.png")))
        self.assertEqual(bundle.read("recognized_text.txt").decode("utf-8"), text)
        self.assertEqual(bundle.read("original_image.png"), b"image")

        supported, reason = pdf_supports_text(text)
        if supported:
            self.assertTrue(pdf_bytes(text).startswith(b"%PDF"))
        else:
            self.assertIn("PDF export", reason)

    def test_gemini_recognition_preserves_unicode_and_sends_inline_image(self):
        class FakeModels:
            def generate_content(self, model, contents):
                self.model = model
                self.contents = contents
                return SimpleNamespace(text="नमस्कार\nThis is handwritten.")

        class FakeClient:
            models = FakeModels()

        client = FakeClient()
        result = recognize_page(
            client, Image.new("RGB", (20, 20), "white"), language="Marathi"
        )
        self.assertEqual(client.models.model, MODEL_ID)
        self.assertIn("Marathi", client.models.contents[0])
        image_part = client.models.contents[1]
        self.assertEqual(image_part.inline_data.mime_type, "image/png")
        image_bytes = image_part.inline_data.data
        self.assertEqual(Image.open(io.BytesIO(image_bytes)).size, (20, 20))
        self.assertEqual(result["text"], "नमस्कार\nThis is handwritten.")

    def test_gemini_single_numeral_prompt_and_empty_response(self):
        class FakeModels:
            def generate_content(self, model, contents):
                self.contents = contents
                return SimpleNamespace(text="७")

        class FakeClient:
            models = FakeModels()

        client = FakeClient()
        result = recognize_page(
            client,
            Image.new("RGB", (20, 20), "white"),
            language="Marathi",
            single_numeral=True,
        )
        self.assertEqual(result["text"], "७")
        self.assertIn("exactly one", client.models.contents[0])

        client.models.generate_content = lambda **kwargs: SimpleNamespace(text="")
        with self.assertRaises(ValueError):
            recognize_page(client, Image.new("RGB", (20, 20), "white"))

    def test_gemini_configuration_and_text_improvement(self):
        with self.assertRaisesRegex(RuntimeError, "API key is missing"):
            load_gemini_client("")

        class FakeModels:
            def generate_content(self, model, contents):
                self.model = model
                self.contents = contents
                return SimpleNamespace(text="सुधारित मजकूर")

        class FakeClient:
            models = FakeModels()

        client = FakeClient()
        improved = improve_text(
            client, "मूळ मजकूर", "Correct spelling and grammar", MODEL_ID
        )
        self.assertEqual(improved, "सुधारित मजकूर")
        self.assertIn("मूळ मजकूर", client.models.contents)
        self.assertEqual(client.models.model, MODEL_ID)


if __name__ == "__main__":
    unittest.main()
