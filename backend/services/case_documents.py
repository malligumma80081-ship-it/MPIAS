import csv
import io
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz
import numpy as np
import pydicom
from PIL import Image, ImageOps, UnidentifiedImageError
from pydicom.errors import InvalidDicomError
from pydicom.pixels.processing import apply_modality_lut, apply_voi_lut

from backend.schemas.prediction import PredictionRequest

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_CASE_FILES = 10
MAX_CASE_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_CASE_TEXT_CHARACTERS = 20_000
MAX_CSV_ROWS = 500
MAX_PDF_PAGES = 30
MAX_IMAGE_DIMENSION = 10_000
MAX_IMAGE_PIXELS = 25_000_000
MAX_OCR_PAGE_DIMENSION = 3_000

ANN_COLUMNS = {
    "pregnancies": "pregnancies",
    "preg": "pregnancies",
    "glucose": "glucose",
    "plas": "glucose",
    "bloodpressure": "blood_pressure",
    "pres": "blood_pressure",
    "skinthickness": "skin_thickness",
    "skin": "skin_thickness",
    "insulin": "insulin",
    "insu": "insulin",
    "bmi": "bmi",
    "mass": "bmi",
    "diabetespedigreefunction": "diabetes_pedigree_function",
    "pedi": "diabetes_pedigree_function",
    "age": "age",
}


class OCRUnavailableError(RuntimeError):
    pass


@dataclass(slots=True)
class ParsedCaseFile:
    file_type: str
    text: str = ""
    image: Image.Image | None = None
    ann_payload: dict[str, Any] | None = None
    ann_skip_reason: str | None = None
    pages: list[dict[str, Any]] | None = None


def _find_tesseract() -> str | None:
    executable = shutil.which("tesseract")
    if executable:
        return executable

    candidates = [
        Path(os.environ.get("ProgramFiles", "C:\\Program Files"))
        / "Tesseract-OCR"
        / "tesseract.exe",
        Path(os.environ.get("ProgramFiles(x86)", "C:\\Program Files (x86)"))
        / "Tesseract-OCR"
        / "tesseract.exe",
    ]
    return next((str(path) for path in candidates if path.is_file()), None)


def _validate_size(content: bytes, filename: str) -> None:
    if not content:
        raise ValueError(f"{filename}: file is empty.")
    if len(content) > MAX_FILE_BYTES:
        raise ValueError(f"{filename}: file exceeds 20 MB.")


def _extract_pdf_pages(content: bytes, filename: str) -> list[dict[str, Any]]:
    if not content.startswith(b"%PDF-"):
        raise ValueError(f"{filename}: invalid PDF file.")

    extracted_pages: list[dict[str, Any]] = []
    tesseract = _find_tesseract()

    try:
        with fitz.open(stream=content, filetype="pdf") as document:
            if document.page_count > MAX_PDF_PAGES:
                raise ValueError(
                    f"{filename}: PDF exceeds the {MAX_PDF_PAGES}-page limit."
                )

            for page_index in range(document.page_count):
                page = document.load_page(page_index)
                extracted_text = page.get_text("text")
                page_text = (
                    extracted_text.strip()
                    if isinstance(extracted_text, str)
                    else ""
                )

                if not page_text:
                    if not tesseract:
                        raise OCRUnavailableError(
                            "Scanned PDFs require the Tesseract OCR executable. "
                            "Install Tesseract and restart the API."
                        )

                    if max(page.rect.width, page.rect.height) > MAX_OCR_PAGE_DIMENSION:
                        raise ValueError(
                            f"{filename}: page dimensions exceed the OCR limit."
                        )
                    pixmap = page.get_pixmap(
                        matrix=fitz.Matrix(1.5, 1.5),
                        alpha=False,
                    )
                    try:
                        process = subprocess.run(
                            [tesseract, "stdin", "stdout", "-l", "eng"],
                            input=pixmap.tobytes("png"),
                            capture_output=True,
                            timeout=45,
                            check=False,
                        )
                    except subprocess.TimeoutExpired as error:
                        raise RuntimeError(
                            f"{filename}: OCR timed out on page {page_index + 1}."
                        ) from error
                    if process.returncode != 0:
                        raise RuntimeError(
                            f"{filename}: OCR failed on page {page_index + 1}."
                        )
                    page_text = process.stdout.decode(
                        "utf-8",
                        errors="replace",
                    ).strip()

                if page_text:
                    extracted_pages.append({
                        "page": page_index + 1,
                        "text": page_text,
                    })
    except (fitz.FileDataError, fitz.EmptyFileError) as error:
        raise ValueError(f"{filename}: invalid PDF file.") from error

    return extracted_pages


def _normalize_dicom_pixels(content: bytes, filename: str) -> Image.Image:
    try:
        dataset = pydicom.dcmread(io.BytesIO(content), force=False)
    except (EOFError, InvalidDicomError, OSError, ValueError) as error:
        raise ValueError(f"{filename}: invalid DICOM file.") from error

    modality = str(getattr(dataset, "Modality", "")).upper()
    if modality not in {"CR", "DX"}:
        raise ValueError(
            f"{filename}: only CR or DX radiography DICOM images are supported."
        )
    try:
        rows = int(dataset.Rows)
        columns = int(dataset.Columns)
        frames = int(getattr(dataset, "NumberOfFrames", 1))
        samples_per_pixel = int(dataset.SamplesPerPixel)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"{filename}: DICOM image dimensions are invalid.") from error
    if (
        rows < 64
        or columns < 64
        or rows > MAX_IMAGE_DIMENSION
        or columns > MAX_IMAGE_DIMENSION
        or rows * columns > 25_000_000
    ):
        raise ValueError(f"{filename}: DICOM image dimensions exceed the supported limit.")
    if frames != 1 or samples_per_pixel != 1:
        raise ValueError(
            f"{filename}: only single-frame grayscale radiographs are supported."
        )
    if str(getattr(dataset, "PhotometricInterpretation", "")).upper() not in {
        "MONOCHROME1",
        "MONOCHROME2",
    }:
        raise ValueError(
            f"{filename}: only monochrome radiographs are supported."
        )

    try:
        pixels = dataset.pixel_array
        pixels = apply_modality_lut(pixels, dataset)
        pixels = apply_voi_lut(pixels, dataset)
    except (
        AttributeError,
        NotImplementedError,
        ValueError,
        RuntimeError,
        TypeError,
    ) as error:
        raise ValueError(
            f"{filename}: DICOM pixels could not be decoded."
        ) from error

    if pixels.ndim != 2:
        raise ValueError(
            f"{filename}: only single-frame grayscale radiographs are supported."
        )
    if max(pixels.shape) > MAX_IMAGE_DIMENSION:
        raise ValueError(f"{filename}: image dimensions exceed the supported limit.")

    pixels = np.asarray(pixels, dtype=np.float32)
    finite_pixels = pixels[np.isfinite(pixels)]
    if finite_pixels.size == 0:
        raise ValueError(f"{filename}: DICOM image has no valid pixel values.")

    low, high = np.percentile(finite_pixels, [1, 99])
    if not math.isfinite(float(low)) or not math.isfinite(float(high)) or high <= low:
        raise ValueError(f"{filename}: DICOM image has no usable contrast.")

    pixels = np.nan_to_num(
        pixels,
        nan=float(low),
        posinf=float(high),
        neginf=float(low),
    )
    normalized = np.clip((pixels - low) / (high - low), 0, 1)
    if str(getattr(dataset, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        normalized = 1 - normalized

    grayscale = Image.fromarray((normalized * 255).astype(np.uint8), mode="L")
    return grayscale.convert("RGB")


def _parse_csv(content: bytes, filename: str) -> ParsedCaseFile:
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{filename}: CSV must be UTF-8 encoded.") from error

    reader = csv.DictReader(io.StringIO(decoded))
    if not reader.fieldnames or any(not name for name in reader.fieldnames):
        raise ValueError(f"{filename}: CSV must include named columns.")

    rows = list(reader)
    if not rows:
        raise ValueError(f"{filename}: CSV contains no data rows.")
    if len(rows) > MAX_CSV_ROWS:
        raise ValueError(f"{filename}: CSV exceeds the {MAX_CSV_ROWS}-row limit.")

    text = decoded.strip()
    ann_payload = None
    skip_reason = (
        "ANN skipped: provide exactly one row with the eight supported "
        "diabetes-risk measurements."
    )

    if len(rows) == 1:
        mapped: dict[str, str | None] = {}
        for key, value in rows[0].items():
            if key is None:
                continue
            normalized_key = re.sub(r"[^a-z]", "", str(key).lower())
            canonical_key = ANN_COLUMNS.get(normalized_key)
            if canonical_key is None:
                continue
            if canonical_key in mapped:
                raise ValueError(
                    f"{filename}: CSV contains duplicate ANN measurement columns."
                )
            mapped[canonical_key] = value
        required = set(PredictionRequest.model_fields)

        if required.issubset(mapped):
            try:
                raw_values: dict[str, int | float] = {}
                for key in required:
                    value = mapped[key]
                    if value is None or not value.strip():
                        raise ValueError(f"{key} is missing")
                    number = float(value)
                    if not math.isfinite(number):
                        raise ValueError("values must be finite numbers")
                    raw_values[key] = number
                for integer_field in ("pregnancies", "age"):
                    integer_value = raw_values[integer_field]
                    if not float(integer_value).is_integer():
                        raise ValueError(
                            f"{integer_field} must be a whole number"
                        )
                    raw_values[integer_field] = int(integer_value)
                validated = PredictionRequest.model_validate(raw_values)
                ann_payload = validated.model_dump()
                skip_reason = None
            except (TypeError, ValueError) as error:
                skip_reason = f"ANN skipped: CSV values are invalid ({error})."

    if len(text) > MAX_CASE_TEXT_CHARACTERS:
        raise ValueError(
            f"{filename}: CSV text exceeds the "
            f"{MAX_CASE_TEXT_CHARACTERS}-character case limit."
        )

    return ParsedCaseFile(
        file_type="csv",
        text=text,
        ann_payload=ann_payload,
        ann_skip_reason=skip_reason,
    )


def parse_case_file(filename: str, content: bytes) -> ParsedCaseFile:
    _validate_size(content, filename)
    suffix = Path(filename).suffix.lower()

    if suffix in {".jpg", ".jpeg", ".png"}:
        try:
            with Image.open(io.BytesIO(content)) as image:
                image_format = (image.format or "").lower()
                if image_format not in {"jpeg", "png"}:
                    raise ValueError(
                        f"{filename}: file content does not match JPEG or PNG."
                    )
                if (
                    min(image.size) < 64
                    or max(image.size) > MAX_IMAGE_DIMENSION
                    or image.width * image.height > MAX_IMAGE_PIXELS
                ):
                    raise ValueError(
                        f"{filename}: image dimensions are outside the supported limits."
                    )
                image.verify()
            with Image.open(io.BytesIO(content)) as image:
                normalized_image = ImageOps.exif_transpose(image).convert("RGB")
        except (
            Image.DecompressionBombError,
            OSError,
            UnidentifiedImageError,
        ) as error:
            raise ValueError(f"{filename}: invalid image file.") from error

        return ParsedCaseFile(file_type="image", image=normalized_image)

    if suffix in {".dcm", ".dicom"}:
        return ParsedCaseFile(
            file_type="dicom",
            image=_normalize_dicom_pixels(content, filename),
        )

    if suffix == ".pdf":
        pages = _extract_pdf_pages(content, filename)
        if not pages:
            raise ValueError(
                f"{filename}: no text was extracted from this PDF."
            )
        return ParsedCaseFile(
            file_type="pdf",
            text="\n\n".join(
                f"[Page {page['page']}]\n{page['text']}" for page in pages
            ),
            pages=pages,
        )

    if suffix == ".txt":
        try:
            text = content.decode("utf-8-sig").strip()
        except UnicodeDecodeError as error:
            raise ValueError(f"{filename}: text file must be UTF-8 encoded.") from error
        if not text:
            raise ValueError(f"{filename}: text file contains no text.")
        return ParsedCaseFile(file_type="text", text=text)

    if suffix == ".csv":
        return _parse_csv(content, filename)

    raise ValueError(
        f"{filename}: unsupported format. Use JPEG/PNG, DICOM, PDF, TXT, or CSV."
    )
