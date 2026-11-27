
from pathlib import Path

from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = (
    BASE_DIR
    / "datasets"
    / "images"
    / "chest_xray"
)

CLASSES = [
    "NORMAL",
    "PNEUMONIA",
]


def inspect_dataset():

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATA_DIR}"
        )

    for split in ["train", "val", "test"]:

        print(f"\n{split.upper()} DATASET")

        for class_name in CLASSES:

            folder = DATA_DIR / split / class_name

            if not folder.exists():
                print(f"WARNING: Missing directory: {folder}")
                continue

            images = [
                path for path in folder.iterdir()
                if path.is_file()
            ]

            valid_images = 0
            invalid_images = 0

            for image_path in images:

                try:
                    with Image.open(image_path) as image:
                        image.verify()

                    valid_images += 1

                except (OSError, SyntaxError):
                    invalid_images += 1

            print(
                f"{class_name}: "
                f"{valid_images} valid, "
                f"{invalid_images} invalid"
            )


if __name__ == "__main__":
    inspect_dataset()
