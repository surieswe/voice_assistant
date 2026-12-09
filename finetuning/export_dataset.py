
"""Export the existing fine-tuning datasets for Google Colab."""

import json
import zipfile
from pathlib import Path

from finetuning.dataset import (
    get_test_samples,
    get_training_samples,
    get_validation_samples,
)

OUTPUT_DIR = Path("finetuning/colab_data")


def export_jsonl(filename: str, samples: list[dict[str, str]]) -> None:
    output_file = OUTPUT_DIR / filename

    with output_file.open("w", encoding="utf-8") as file:
        for sample in samples:
            file.write(
                json.dumps(sample, ensure_ascii=False) + "\n"
            )

    print(f"{filename}: {len(samples)} samples")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    training = get_training_samples()
    validation = get_validation_samples()
    testing = get_test_samples()

    export_jsonl("train.jsonl", training)
    export_jsonl("validation.jsonl", validation)
    export_jsonl("test.jsonl", testing)

    zip_path = Path("finetuning/colab_dataset.zip")

    with zipfile.ZipFile(
        zip_path, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for filename in ("train.jsonl", "validation.jsonl", "test.jsonl"):
            file_path = OUTPUT_DIR / filename
            archive.write(file_path, arcname=filename)

    print("\nDataset export completed.")
    print(f"Training: {len(training)}")
    print(f"Validation: {len(validation)}")
    print(f"Testing: {len(testing)}")
    print(f"ZIP file: {zip_path}")


if __name__ == "__main__":
    main()
