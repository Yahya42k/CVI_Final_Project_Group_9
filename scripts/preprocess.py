from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd


def load_image(image_path: str):
    """
    Load an image from disk using OpenCV, then convert it
    from BGR format to RGB format.
    """
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def preprocess_image(image):
    """
    Apply preprocessing steps to match the simulator test pipeline:
    1. Crop the road area
    2. Convert RGB to YUV
    3. Apply Gaussian blur
    4. Resize to 200 x 66
    5. Normalize pixel values to [0, 1]
    """
    image = image[60:135, :, :]
    image = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
    image = cv2.GaussianBlur(image, (3, 3), 0)
    image = cv2.resize(image, (200, 66))
    image = image / 255.0

    return image


def preview_preprocessing(input_csv: str) -> None:
    """
    Load one sample image from the dataset and show
    the original image and preprocessed image.
    """
    df = pd.read_csv(input_csv)

    image_path = df.loc[0, "center"]
    original_image = load_image(image_path)
    processed_image = preprocess_image(original_image)

    print(f"Image path: {image_path}")
    print(f"Original shape: {original_image.shape}")
    print(f"Processed shape: {processed_image.shape}")

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(original_image)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(processed_image)
    plt.title("Preprocessed Image")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    preview_preprocessing("data/train.csv")
