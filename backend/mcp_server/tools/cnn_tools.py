import sys
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from backend.services import cnn_service

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

UPLOAD_DIR = Path("uploads").resolve()

def register_cnn_tools(mcp):

    @mcp.tool()
    def cnn_chest_xray_analysis(
        image_id: str
    ) -> dict:
        """
        Run the existing research CNN on a previously
        uploaded and authorized chest X-ray image.

        This is not a clinical diagnosis.
        """

        if not image_id or "/" in image_id or "\\" in image_id:
            return {
                "status": "ERROR",
                "message": "Invalid image identifier."
            }

        image_path = (UPLOAD_DIR / image_id).resolve()

        if image_path.parent != UPLOAD_DIR:
            return {
                "status": "ERROR",
                "message": "Invalid upload location."
            }

        if not image_path.is_file():
            return {
                "status": "ERROR",
                "message": "Uploaded image not found."
            }

        if image_path.suffix.lower() not in {
            ".png", ".jpg", ".jpeg"
        }:
            return {
                "status": "ERROR",
                "message": "Only PNG and JPEG files are supported."
            }

        if image_path.stat().st_size > 10 * 1024 * 1024:
            return {
                "status": "ERROR",
                "message": "Image exceeds 10 MB."
            }

        try:
            with Image.open(image_path) as image:
                result = cnn_service.predict_image(image.copy())
        except UnidentifiedImageError:
            return {
                "status": "ERROR",
                "message": "Invalid or unsupported image file."
            }
        except FileNotFoundError as e:
            return {
                "status": "ERROR",
                "message": f"CNN model unavailable: {e!s}"
            }
        except (OSError, ValueError, RuntimeError) as e:
            return {
                "status": "ERROR",
                "message": f"CNN analysis failed: {e!s}"
            }

        return {
            "status": "SUCCESS",
            "research_result": result,
            "disclaimer": (
                "Research classification only. "
                "Not a clinical interpretation."
            )
        }