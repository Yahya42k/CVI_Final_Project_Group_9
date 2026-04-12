import math

import numpy as np
import pandas as pd

from augment import augment_image
from preprocess import load_image, preprocess_image


def create_batches(
    csv_path: str,
    batch_size: int = 32,
    is_training: bool = True,
):
    """
    Yield batches of images and steering angles.
    """
    df = pd.read_csv(csv_path)
    num_samples = len(df)

    while True:
        df = df.sample(frac=1).reset_index(drop=True)

        for start_index in range(0, num_samples, batch_size):
            end_index = min(start_index + batch_size, num_samples)
            batch_df = df.iloc[start_index:end_index]

            images = []
            steering_angles = []

            for _, row in batch_df.iterrows():
                image_path = row["center"]
                steering_angle = float(row["steering"])

                image = load_image(image_path)

                if is_training:
                    image, steering_angle = augment_image(
                        image,
                        steering_angle,
                    )

                image = preprocess_image(image)

                images.append(image)
                steering_angles.append(steering_angle)

            x_batch = np.array(images)
            y_batch = np.array(steering_angles)

            yield x_batch, y_batch


def get_steps_per_epoch(csv_path: str, batch_size: int) -> int:
    """
    Return the number of steps needed for one full pass through the dataset.
    """
    df = pd.read_csv(csv_path)
    return math.ceil(len(df) / batch_size)


if __name__ == "__main__":
    train_csv = "data/train.csv"
    batch_size = 32

    train_generator = create_batches(
        csv_path=train_csv,
        batch_size=batch_size,
        is_training=True,
    )

    x_batch, y_batch = next(train_generator)

    print(f"Image batch shape: {x_batch.shape}")
    print(f"Steering batch shape: {y_batch.shape}")
    print(f"Steps per epoch: {get_steps_per_epoch(train_csv, batch_size)}")
