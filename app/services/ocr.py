"""Turning an uploaded file into page-level text.

Indian property documents arrive in three shapes: PDFs exported from a word
processor (real text layer), PDFs that are photographs of a registered deed
(no text layer), and phone photos. The first needs no OCR at all, and running
OCR on it anyway would be slower *and* less accurate than reading the text
that is already there — so each page is handled according to what it actually
contains, not according to the file extension.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.core.errors import DocumentProcessingError
from app.core.logging import get_logger

logger = get_logger(__name__)

# Below this many characters a PDF page is treated as scanned. A genuine text
# page carries far more; a scanned one usually yields a stray header or
# nothing at all.
TEXT_LAYER_MIN_CHARS = 120

SUPPORTED_IMAGE_TYPES = {
    "image/jpeg", "image/jpg", "image/png", "image/tiff", "image/webp", "image/bmp",
}
SUPPORTED_PDF_TYPES = {"application/pdf"}


@dataclass(slots=True)
class PageText:
    page: int
    text: str
    confidence: float | None = None
    source: str = "text_layer"

    def to_dict(self) -> dict[str, Any]:
        return {
            "page": self.page,
            "text": self.text,
            "confidence": self.confidence,
            "source": self.source,
        }


@dataclass(slots=True)
class OcrResult:
    pages: list[PageText] = field(default_factory=list)
    engine: str = "none"
    duration_ms: int = 0
    # True when every page came from an embedded text layer.
    has_text_layer: bool = False

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)

    @property
    def character_count(self) -> int:
        return sum(len(p.text) for p in self.pages)

    @property
    def mean_confidence(self) -> float | None:
        scored = [p.confidence for p in self.pages if p.confidence is not None]
        return round(sum(scored) / len(scored), 4) if scored else None

    @property
    def is_empty(self) -> bool:
        return self.character_count < 20


def _configure_tesseract() -> Any:
    try:
        import pytesseract
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise DocumentProcessingError(
            "OCR support is not installed.", code="ocr_unavailable"
        ) from exc
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
    return pytesseract


def tesseract_available() -> bool:
    """Whether the OCR binary can actually be run.

    Checked before processing so a missing binary surfaces as a clear error
    instead of a stack trace halfway through a document.
    """
    try:
        pytesseract = _configure_tesseract()
        pytesseract.get_tesseract_version()
    except Exception:
        return False
    return True


def _ocr_image_bytes(data: bytes, page_number: int) -> PageText:
    """Run tesseract over one rendered page or photo."""
    pytesseract = _configure_tesseract()
    from PIL import Image

    try:
        image = Image.open(io.BytesIO(data))
        # Tesseract is markedly better on greyscale than on colour scans.
        if image.mode not in {"L", "RGB"}:
            image = image.convert("RGB")
    except Exception as exc:
        raise DocumentProcessingError(
            f"Page {page_number} could not be read as an image.", code="image_unreadable"
        ) from exc

    config = "--oem 3 --psm 3"
    try:
        details = pytesseract.image_to_data(
            image,
            lang=settings.ocr_language,
            config=config,
            output_type=pytesseract.Output.DICT,
        )
    except Exception as exc:
        raise DocumentProcessingError(
            "The OCR engine failed. Check that tesseract is installed.",
            code="ocr_failed",
        ) from exc

    words: list[str] = []
    confidences: list[float] = []
    for word, raw_conf in zip(details.get("text", []), details.get("conf", []), strict=False):
        text = (word or "").strip()
        if not text:
            continue
        words.append(text)
        try:
            conf = float(raw_conf)
        except (TypeError, ValueError):
            continue
        # Tesseract reports -1 for words it did not score.
        if conf >= 0:
            confidences.append(conf / 100.0)

    return PageText(
        page=page_number,
        text=" ".join(words),
        confidence=round(sum(confidences) / len(confidences), 4) if confidences else None,
        source="ocr",
    )


def _extract_pdf(path: Path) -> OcrResult:
    """Read a PDF page by page, OCRing only the pages that need it."""
    import pypdfium2 as pdfium

    started = time.perf_counter()
    pages: list[PageText] = []
    ocr_used = False

    try:
        document = pdfium.PdfDocument(str(path))
    except Exception as exc:
        raise DocumentProcessingError(
            "The PDF could not be opened. It may be corrupt or password protected.",
            code="pdf_unreadable",
        ) from exc

    try:
        total = min(len(document), settings.ocr_max_pages)
        if len(document) > settings.ocr_max_pages:
            logger.warning(
                "ocr.page_limit_reached",
                pages=len(document),
                limit=settings.ocr_max_pages,
            )

        for index in range(total):
            page_number = index + 1
            page = document[index]
            try:
                # get_text_bounded() over the whole page; get_text_range()
                # with default arguments is deprecated in pypdfium2.
                layer_text = page.get_textpage().get_text_bounded().strip()
            except Exception:
                layer_text = ""

            if len(layer_text) >= TEXT_LAYER_MIN_CHARS:
                pages.append(
                    PageText(page=page_number, text=layer_text, source="text_layer")
                )
                continue

            # Scanned page: render and OCR it.
            scale = settings.ocr_dpi / 72
            bitmap = page.render(scale=scale, draw_annots=False)
            buffer = io.BytesIO()
            bitmap.to_pil().save(buffer, format="PNG")
            pages.append(_ocr_image_bytes(buffer.getvalue(), page_number))
            ocr_used = True
    finally:
        document.close()

    return OcrResult(
        pages=pages,
        engine="tesseract+pdfium" if ocr_used else "pdfium",
        duration_ms=int((time.perf_counter() - started) * 1000),
        has_text_layer=not ocr_used,
    )


def extract_text(path: Path, content_type: str) -> OcrResult:
    """Extract page-level text from a document on disk."""
    normalized = (content_type or "").split(";")[0].strip().lower()

    if normalized in SUPPORTED_PDF_TYPES:
        return _extract_pdf(path)

    if normalized in SUPPORTED_IMAGE_TYPES:
        started = time.perf_counter()
        page = _ocr_image_bytes(path.read_bytes(), 1)
        return OcrResult(
            pages=[page],
            engine="tesseract",
            duration_ms=int((time.perf_counter() - started) * 1000),
            has_text_layer=False,
        )

    raise DocumentProcessingError(
        f"Unsupported document type '{content_type}'. Upload a PDF or an image.",
        code="unsupported_document_type",
    )
