"""ETL entry point. Developed on 3.12 (see .python-version), tested on 3.10 in CI."""
import pandas as pd


def run(path: str) -> int:
    frame = pd.read_csv(path)
    return len(frame)
