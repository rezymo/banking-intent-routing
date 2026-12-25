"""Shared text preparation and reporting helpers."""

import re
import unicodedata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def normalise(text):
    """Remove links and email addresses while retaining words and digits.

    Args:
        text: Original English message.

    Returns:
        Case-folded text with whitespace collapsed.
    """
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"https?://\S+|www\.\S+|\S+@\S+", " ", text)
    return " ".join(text.split())


def clean(frame, blocked=()):
    """Keep one nonempty normalised document per split.

    Args:
        frame: Source text and reference labels.
        blocked: Documents already retained upstream.

    Returns:
        Filtered copy with a fresh index.
    """
    result = frame.assign(text=frame.text.map(normalise))
    return (
        result.loc[result.text.ne("") & ~result.text.isin(blocked)]
        .drop_duplicates("text")
        .reset_index(drop=True)
    )


def save(name):
    """Write the current figure.

    Args:
        name: Relative file stem.
    """
    plt.tight_layout()
    plt.savefig(f"reports/{name}.png", dpi=160, bbox_inches="tight")
    plt.close()


def audit(splits):
    """Describe split sizes, class mix and length after cleaning.

    Args:
        splits: Named pairs of raw counts and cleaned frames.
    """
    Path("reports").mkdir(exist_ok=True)
    rows = []
    for name, (count, frame) in splits.items():
        lengths = frame.text.str.split().str.len()
        rows.append(
            [
                name,
                count,
                len(frame),
                count - len(frame),
                frame.label.nunique(),
                lengths.median(),
                lengths.quantile(0.95),
            ]
        )
    pd.DataFrame(
        rows,
        columns=[
            "Split",
            "Original",
            "Kept",
            "Excluded",
            "Labels",
            "Median words",
            "P95 words",
        ],
    ).to_csv("reports/audit.csv", index=False)
    train = next(iter(splits.values()))[1]
    train.label.value_counts().rename_axis("Label").to_csv(
        "reports/class_counts.csv", header=["Count"]
    )
    lengths = train.text.str.split().str.len()
    limit = max(2, int(lengths.quantile(0.99)))
    plt.figure(figsize=(7, 3))
    plt.hist(
        lengths.clip(upper=limit),
        bins=min(28, limit),
        color="#216870",
        edgecolor="white",
    )
    plt.title("Training message lengths")
    plt.xlabel(f"Words per message (capped at {limit})")
    plt.ylabel("Messages (count)")
    save("lengths")


def report(summary):
    """Embed verified metrics and plots into the repository landing page.

    Args:
        summary: Markdown findings from the current run.
    """
    path = Path("README.md")
    start = path.read_text().split("<!-- run -->")[0]
    path.write_text(start + "<!-- run -->\n\n" + summary.strip() + "\n")
