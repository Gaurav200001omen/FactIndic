import re
import unicodedata
import pandas as pd


def clean_text(text: str) -> str:
    """Normalize Unicode and remove extra whitespace without losing Indic characters or numbers."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_and_preprocess(csv_path: str = "data/factindic_dataset.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["source_text"] = df["source_text"].apply(clean_text)
    df["reference_summary"] = df["reference_summary"].apply(clean_text)
    df["source_word_count"] = df["source_text"].apply(lambda x: len(x.split()))
    return df


if __name__ == "__main__":
    df = load_and_preprocess()
    print(f"Loaded {len(df)} samples successfully.")
    print(df[["id", "language", "text_type", "source_word_count"]].head(10))
