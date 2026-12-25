"""Read the two official BANKING77 files."""

from pathlib import Path
from urllib.request import urlopen
import io
import hashlib
import pandas as pd


def load(split):
    """Cache one verified CSV for later runs.

    Args:
        split: Official train or test name.

    Returns:
        Frame with text and label columns.
    """
    file = Path("data/raw") / f"{split}.csv"
    file.parent.mkdir(parents=True, exist_ok=True)
    if file.exists():
        blob = file.read_bytes()
    else:
        path = f"PolyAI-LDN/task-specific-datasets/master/banking_data/{split}.csv"
        try:
            with urlopen(
                "https://raw.githubusercontent.com/" + path, timeout=60
            ) as stream:
                blob = stream.read()
        except OSError:
            with urlopen(
                "https://cdn.jsdelivr.net/gh/" + path.replace("/master/", "@master/"),
                timeout=60,
            ) as stream:
                blob = stream.read()
    frame = pd.read_csv(io.BytesIO(blob), keep_default_na=False).rename(
        columns={"category": "label"}
    )
    if (
        frame.label.nunique() != 77
        or len(frame) != {"train": 10003, "test": 3080}[split]
    ):
        raise ValueError("Check the original BANKING77 CSV format and label count.")
    file.write_bytes(blob)
    file.with_suffix(".sha256").write_text(hashlib.sha256(blob).hexdigest())
    return frame[["text", "label"]]
