import random

import matplotlib.pyplot as plt
import pandas as pd

random.seed(42)


def balance_dataset(
    input_csv: str,
    output_csv: str,
    num_bins: int = 25,
    samples_per_bin: int = 400,
) -> None:
    """
    Balance the dataset by limiting the number of samples
    in each steering-angle bin, then save the balanced CSV
    and display the final histogram.
    """
    df = pd.read_csv(input_csv)

    bin_ids = pd.cut(
        df["steering"],
        bins=num_bins,
        labels=False,
        include_lowest=True,
    )

    df["bin"] = bin_ids

    print("Bin counts before balancing:")
    print(df["bin"].value_counts().sort_index())

    indices_to_remove = []

    for bin_index in range(num_bins):
        bin_indices = df[df["bin"] == bin_index].index.tolist()

        if len(bin_indices) > samples_per_bin:
            extra_count = len(bin_indices) - samples_per_bin
            remove_indices = random.sample(bin_indices, extra_count)
            indices_to_remove.extend(remove_indices)

    balanced_df = df.drop(indices_to_remove).copy()
    balanced_df.drop(columns=["bin"], inplace=True)

    print(f"\nTotal samples before balancing: {len(df)}")
    print(f"Total samples removed: {len(indices_to_remove)}")
    print(f"Total samples after balancing: {len(balanced_df)}")

    balanced_df.to_csv(output_csv, index=False)
    print(f"\nBalanced dataset saved to: {output_csv}")

    plt.figure(figsize=(10, 5))
    plt.hist(balanced_df["steering"], bins=num_bins)
    plt.axhline(y=samples_per_bin, linestyle="--")
    plt.title("Balanced Steering Angle Distribution")
    plt.xlabel("Steering Angle")
    plt.ylabel("Number of Samples")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    balance_dataset(
        input_csv="data/driving_log_clean.csv",
        output_csv="data/driving_log_balanced.csv",
        num_bins=25,
        samples_per_bin=400,
    )
