"""Run the banking support routing experiment."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
from threadpoolctl import threadpool_limits
from src.common import audit, clean, report, save
from src.dataset import load
from src.models import candidates, rank
from src.policy import sweep, choose


def run(development, holdout):
    """Select a classifier and cutoff before evaluating the holdout.

    Args:
        development: Official training examples.
        holdout: Official test examples.
    """
    pool = clean(development)
    fit, val = train_test_split(
        pool, test_size=0.2, stratify=pool.label, random_state=42
    )
    test = clean(holdout, pool.text)
    audit(
        {
            "Train": (len(fit) + len(development) - len(pool), fit),
            "Validation": (len(val), val),
            "Test": (len(holdout), test),
        }
    )
    rows = []
    best = -1
    for name, model in candidates().items():
        model.fit(fit.text, fit.label)
        predicted, margin = rank(model, val.text)
        score = f1_score(val.label, predicted, average="macro")
        rows.append((name, score, np.mean(predicted == val.label.to_numpy())))
        if score > best:
            best = score
            winner = name
            frozen = model
            curve = sweep(val.label.to_numpy(), predicted, margin)
    scores = pd.DataFrame(rows, columns=["Model", "Macro F1", "Accuracy"])
    scores.to_csv("reports/models.csv", index=False)
    curve.to_csv("reports/policy.csv", index=False)
    cutoff, met = choose(curve)
    # Refitting would change the scale of the margin.
    truth = test.label.to_numpy()
    labels, gaps = rank(frozen, test.text)
    correct = truth == labels
    auto = gaps >= cutoff.threshold
    accuracy = correct[auto].mean() if auto.any() else np.nan
    results = pd.DataFrame(
        {"intent": truth, "predicted": labels, "auto": auto, "correct": correct}
    )
    per_intent = pd.DataFrame(
        classification_report(truth, labels, output_dict=True, zero_division=0)
    ).T
    per_intent.to_csv("reports/intents.csv")
    errors = (
        results.loc[~correct]
        .groupby(["intent", "predicted"])
        .size()
        .sort_values(ascending=False)
    )
    errors.rename("count").to_csv("reports/confusions.csv")
    results.groupby("intent").agg(
        cases=("auto", "size"), coverage=("auto", "mean"), accuracy=("correct", "mean")
    ).to_csv("reports/queues.csv")
    pd.DataFrame(
        [
            dict(
                model=winner,
                macro_f1=f1_score(truth, labels, average="macro"),
                accuracy=correct.mean(),
                routed=auto.sum(),
                review=(~auto).sum(),
                wrong_auto=(auto & ~correct).sum(),
                threshold=cutoff.threshold,
            )
        ]
    ).to_csv("reports/test.csv", index=False)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    left.barh(scores.Model, scores["Macro F1"], color="#16676b")
    left.set(
        title="Validation by representation",
        xlabel="Macro F1 (0–1)",
        ylabel="Pipeline",
        xlim=(0, 1),
    )
    right.plot(100 * curve.coverage, 100 * curve.accuracy, color="#16676b")
    right.scatter(
        100 * cutoff.coverage,
        100 * cutoff.accuracy,
        color="#b45220",
        label="Chosen on validation",
    )
    right.axhline(90, color="grey", ls="--")
    right.set(
        title="Validation routing trade-off",
        xlabel="Automatically routed (%)",
        ylabel="Accuracy among routed (%)",
    )
    right.legend(fontsize=8)
    save("selection")
    counts = [(correct & auto).sum(), (~correct & auto).sum(), (~auto).sum()]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar_label(
        ax.barh(
            ["Correct route", "Wrong route", "Held for review"],
            counts,
            color=["#146b70", "#b45220", "#65768a"],
        ),
        padding=4,
    )
    ax.set(
        title="Test messages under the frozen rule",
        xlabel="Messages (count)",
        ylabel="Outcome",
        xlim=(0, max(counts) * 1.18),
    )
    save("outcomes")
    note = (
        "The validation target was met."
        if met
        else "No candidate met 90% on validation. The table uses the most accurate candidate as a diagnostic."
    )
    pair = (
        "No errors."
        if errors.empty
        else f"The most frequent confusion was `{errors.index[0][0]}` → `{errors.index[0][1]}` ({errors.iloc[0]} messages)."
    )
    report(
        f"""## Run summary

**{winner}** led validation with macro F1 of {best:.3f}. {note} The retained development pool had {len(fit):,} fitting and {len(val):,} validation messages.

![Validation model scores and routing trade-off](reports/selection.png)

### What reaches the queue?

Across {len(test):,} retained test messages, forcing a decision gave {correct.mean():.1%} accuracy and {f1_score(truth,labels,average='macro'):.3f} macro F1. The frozen rule routed **{auto.mean():.1%}** automatically, with **{accuracy:.1%}** accuracy on those messages. It left {(~auto).sum():,} for review and made {(auto&~correct).sum():,} automatic errors. No reviewer outcome is assumed.

![Correct, wrong and deferred messages](reports/outcomes.png)

{pair} These counts cover all predictions before deferral. Check [each intent](reports/queues.csv) before applying a single threshold across teams.

### Data checks

![Message lengths](reports/lengths.png)

[Cleaning](reports/audit.csv) · [Class counts](reports/class_counts.csv) · [Models](reports/models.csv) · [Thresholds](reports/policy.csv) · [Holdout](reports/test.csv) · [Class metrics](reports/intents.csv) · [Confusions](reports/confusions.csv)"""
    )


if __name__ == "__main__":
    with threadpool_limits(2):
        run(load("train"), load("test"))
