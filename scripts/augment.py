import random

import cv2
import numpy as np


def random_flip(image, steering_angle):
    """
    Randomly flip the image horizontally.
    If flipped, reverse the steering angle.
    """
    if random.random() < 0.5:
        image = cv2.flip(image, 1)
        steering_angle = -steering_angle

    return image, steering_angle


def random_brightness(image):
    """
    Randomly adjust image brightness.
    """
    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    brightness_scale = 0.5 + np.random.rand()
    hsv_image[:, :, 2] = hsv_image[:, :, 2] * brightness_scale
    hsv_image[:, :, 2] = np.clip(hsv_image[:, :, 2], 0, 255)
    image = cv2.cvtColor(hsv_image.astype(np.uint8), cv2.COLOR_HSV2RGB)

    return image


def random_pan(image):
    """
    Randomly shift the image horizontally and vertically.
    """
    x_shift = int(20 * (random.random() - 0.5))
    y_shift = int(10 * (random.random() - 0.5))

    transform_matrix = np.float32(
        [
            [1, 0, x_shift],
            [0, 1, y_shift],
        ]
    )

    height, width = image.shape[:2]
    image = cv2.warpAffine(image, transform_matrix, (width, height))

    return image


def augment_image(image, steering_angle):
    """
    Apply random augmentation to a training image.
    """
    if random.random() < 0.5:
        image, steering_angle = random_flip(image, steering_angle)

    if random.random() < 0.5:
        image = random_brightness(image)

    if random.random() < 0.5:
        image = random_pan(image)

    return image, steering_angle
