"""
Split comments.csv into train/dev/test with roughly 70/15/15 ratios.

This script uses stratified sampling across three categories:
- Non-CB
- CB_Explicit
- CB_Implicit

It preserves the overall label/expression distribution in each split,
while still making dev and test distinct subsets.
"""

from pathlib import Path
import numpy as np
import pandas as pd

INPUT_CSV = Path("comments.csv")
OUTPUT_FILES = {
    "train": Path("train.csv"),
    "dev": Path("dev.csv"),
    "test": Path("test.csv"),
}
RANDOM_SEED = 42
FRACTIONS = {"train": 0.70, "dev": 0.15, "test": 0.15}


def build_split_category(df: pd.DataFrame) -> pd.Series:
    def _category(row):
        if row["label"] == "CB":
            expr = row["expression"]
            if expr == "Explicit":
                return "CB_Explicit"
            if expr == "Implicit":
                return "CB_Implicit"
            return "CB_Unknown"
        return "Non-CB"

    return df.apply(_category, axis=1)


def allocate_group_indices(n: int) -> tuple[int, int, int]:
    train_n = int(n * FRACTIONS["train"])
    dev_n = int(n * FRACTIONS["dev"])
    test_n = n - train_n - dev_n
    return train_n, dev_n, test_n


def split_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["split_category"] = build_split_category(df)
    df["split"] = ""

    for category, group in df.groupby("split_category", sort=False):
        group = group.sample(frac=1, random_state=RANDOM_SEED).reset_index()
        train_n, dev_n, test_n = allocate_group_indices(len(group))
        if train_n + dev_n + test_n != len(group):
            test_n = len(group) - train_n - dev_n

        group.loc[: train_n - 1, "split"] = "train"
        group.loc[train_n : train_n + dev_n - 1, "split"] = "dev"
        group.loc[train_n + dev_n :, "split"] = "test"
        df.loc[group["index"], "split"] = group["split"].values

    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    return df


def main() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)
    split_df = split_dataframe(df)

    for split_name, output_path in OUTPUT_FILES.items():
        subset = split_df[split_df["split"] == split_name].drop(columns=["split", "split_category"])
        subset.to_csv(output_path, index=False)
        print(f"Wrote {len(subset)} rows to {output_path}")

    print("\nSplit distribution by label and expression:")
    for split_name in ["train", "dev", "test"]:
        subset = split_df[split_df["split"] == split_name]
        print(f"\n{split_name}: {len(subset)} rows")
        print(subset.groupby(["label", "expression"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
