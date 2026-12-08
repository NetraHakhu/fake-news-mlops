"""Stage 1: clean the raw CSVs and write data/processed.csv."""
import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def clean(text: str) -> str:
    text = str(text)
    # Real articles start with "CITY (Reuters) - ", a label leak. Remove it.
    text = re.sub(r"^.{0,60}\(Reuters\)\s*-\s*", "", text)
    text = re.sub(r"http\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def main() -> None:
    fake = pd.read_csv(DATA_DIR / "Fake.csv")
    real = pd.read_csv(DATA_DIR / "True.csv")
    fake["label"] = 0  # 0 = fake
    real["label"] = 1  # 1 = real
    df = pd.concat([fake, real], ignore_index=True)
    df["content"] = (df["title"].fillna("") + " " + df["text"].fillna("")).map(clean)
    df = df[df["content"].str.len() > 20].drop_duplicates(subset="content")
    df[["content", "label"]].to_csv(DATA_DIR / "processed.csv", index=False)
    print(f"wrote {len(df)} rows -> data/processed.csv")


if __name__ == "__main__":
    main()