from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def split_dataset(
    input_csv: str,
    train_csv: str,
    val_csv: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> None:
    """
    Split the balanced dataset into training and validation sets.
    """
    df = pd.read_csv(input_csv)

    train_df, val_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )

    Path(train_csv).parent.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)

    print(f"Total samples: {len(df)}")
    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    print(f"Training CSV saved to: {train_csv}")
    print(f"Validation CSV saved to: {val_csv}")


if __name__ == "__main__":
    split_dataset(
        input_csv="data/driving_log_balanced.csv",
        train_csv="data/train.csv",
        val_csv="data/val.csv",
        test_size=0.2,
        random_state=42,
    )
