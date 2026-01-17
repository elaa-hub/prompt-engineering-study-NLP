import pandas as pd

def load_dataset(path):
    """
    Load a CSV dataset and perform basic validation.
    """
    df = pd.read_csv(path)

    if "text" not in df.columns:
        raise ValueError("Missing 'text' column in dataset")

    if len(df) < 50:
        raise ValueError("Dataset too small (minimum 50 texts required)")

    return df
