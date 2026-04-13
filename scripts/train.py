import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ModelCheckpoint

from data_generator import create_batches, get_steps_per_epoch
from model import build_model


def train_model(
    train_csv: str,
    val_csv: str,
    batch_size: int = 32,
    epochs: int = 10,
) -> None:
    """
    Train the steering angle model using training and validation generators.
    """
    train_generator = create_batches(
        csv_path=train_csv,
        batch_size=batch_size,
        is_training=True,
    )

    val_generator = create_batches(
        csv_path=val_csv,
        batch_size=batch_size,
        is_training=False,
    )

    train_steps = get_steps_per_epoch(train_csv, batch_size)
    val_steps = get_steps_per_epoch(val_csv, batch_size)

    model = build_model()

    checkpoint = ModelCheckpoint(
        filepath="model.h5",
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )

    history = model.fit(
        train_generator,
        steps_per_epoch=train_steps,
        validation_data=val_generator,
        validation_steps=val_steps,
        epochs=epochs,
        callbacks=[checkpoint],
        verbose=1,
    )

    plot_training_history(history)


def plot_training_history(history) -> None:
    """
    Plot training and validation loss curves.
    """
    plt.figure(figsize=(10, 5))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    train_model(
        train_csv="data/train.csv",
        val_csv="data/val.csv",
        batch_size=32,
        epochs=10,
    )
