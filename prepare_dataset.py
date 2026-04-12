import os
from pathlib import Path

import pandas as pd


def extract_filename(image_path: str) -> str:
    """Return only the image file name from a full path."""
    return os.path.basename(str(image_path).strip())


def build_relative_image_path(filename: str) -> str:
    """Build a portable relative path inside the project."""
    return str(Path("data") / "IMG" / filename)


def prepare_dataset(input_csv: str, output_csv: str) -> None:
    """Clean the raw driving log and save a portable version."""
    column_names = [
        "center",
        "left",
        "right",
        "steering",
        "throttle",
        "brake",
        "speed",
    ]

    df = pd.read_csv(input_csv, names=column_names)

    cleaned_df = df[["center", "steering"]].copy()

    cleaned_df["center"] = cleaned_df["center"].apply(extract_filename)
    cleaned_df["center"] = cleaned_df["center"].apply(build_relative_image_path)

    cleaned_df.to_csv(output_csv, index=False)

    print(f"Cleaned dataset saved to: {output_csv}")
    print(f"Total samples: {len(cleaned_df)}")
    print(cleaned_df.head())


if __name__ == "__main__":
    prepare_dataset("data/driving_log.csv", "data/driving_log_clean.csv")
