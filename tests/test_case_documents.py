import io

import fitz
import numpy as np
import pytest
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (
    ExplicitVRLittleEndian,
    SecondaryCaptureImageStorage,
    generate_uid,
)

from backend.services import case_documents
from backend.services.case_documents import parse_case_file


def _create_dicom() -> bytes:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    dataset = FileDataset(
        io.BytesIO(),
        {},
        file_meta=file_meta,
        preamble=b"\0" * 128,
    )
    dataset.SOPClassUID = file_meta.MediaStorageSOPClassUID
    dataset.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    dataset.Modality = "DX"
    dataset.Rows = 64
    dataset.Columns = 64
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 0
    dataset.PixelData = np.arange(64 * 64, dtype=np.uint16).tobytes()

    buffer = io.BytesIO()
    dataset.save_as(buffer, enforce_file_format=True)
    return buffer.getvalue()


def test_parses_png_image():
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buffer, format="PNG")

    parsed = parse_case_file("xray.png", buffer.getvalue())

    assert parsed.file_type == "image"
    assert parsed.image is not None
    assert parsed.image.mode == "RGB"


def test_parses_single_frame_radiology_dicom():
    parsed = parse_case_file("xray.dcm", _create_dicom())

    assert parsed.file_type == "dicom"
    assert parsed.image is not None
    assert parsed.image.size == (64, 64)


def test_rejects_non_radiography_dicom():
    content = _create_dicom()
    dataset = case_documents.pydicom.dcmread(io.BytesIO(content))
    dataset.Modality = "CT"
    buffer = io.BytesIO()
    dataset.save_as(buffer, enforce_file_format=True)

    with pytest.raises(ValueError, match="only CR or DX"):
        parse_case_file("image.dcm", buffer.getvalue())


def test_parses_text_pdf_without_ocr():
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "History: cough and fever.")
    content = document.tobytes()
    document.close()

    parsed = parse_case_file("history.pdf", content)

    assert "cough and fever" in parsed.text


def test_scanned_pdf_uses_ocr_without_writing_input_to_disk(monkeypatch):
    document = fitz.open()
    page = document.new_page()
    image_buffer = io.BytesIO()
    Image.new("RGB", (20, 20), "white").save(image_buffer, format="PNG")
    page.insert_image(
        fitz.Rect(50, 50, 150, 150),
        stream=image_buffer.getvalue(),
    )
    content = document.tobytes()
    document.close()
    calls = []

    class OCRResult:
        returncode = 0
        stdout = b"Scanned clinical history"

    monkeypatch.setattr(case_documents.shutil, "which", lambda _: "tesseract.exe")
    monkeypatch.setattr(
        case_documents.subprocess,
        "run",
        lambda *args, **kwargs: (calls.append((args, kwargs)) or OCRResult()),
    )

    parsed = parse_case_file("scan.pdf", content)

    assert "Scanned clinical history" in parsed.text
    assert calls[0][1]["input"].startswith(b"\x89PNG")


def test_csv_ann_payload_requires_single_valid_row():
    csv_content = (
        b"Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,"
        b"DiabetesPedigreeFunction,Age\n"
        b"1,120,70,20,80,25,0.5,35\n"
    )

    parsed = parse_case_file("measurements.csv", csv_content)

    assert parsed.ann_payload == {
        "pregnancies": 1,
        "glucose": 120.0,
        "blood_pressure": 70.0,
        "skin_thickness": 20.0,
        "insulin": 80.0,
        "bmi": 25.0,
        "diabetes_pedigree_function": 0.5,
        "age": 35,
    }


def test_rejects_unsupported_and_invalid_files():
    with pytest.raises(ValueError, match="unsupported format"):
        parse_case_file("report.docx", b"data")

    with pytest.raises(ValueError, match="invalid image"):
        parse_case_file("xray.png", b"not an image")
