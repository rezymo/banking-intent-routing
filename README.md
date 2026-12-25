# Routing banking support requests

When should a support system ask a person to choose the queue? This experiment uses 77 English banking intents. It reports how many requests a rule can route automatically and how many of those decisions are wrong.

[Study design](docs/design.md) · [Data and licence](docs/data.md) · [Run locally](docs/run.md)

A sparse word model gives a useful reference for short messages. Adding character fragments tests whether partial word matches justify a bigger vocabulary. A low margin means two queues scored similarly. The margin is a ranking signal, not a calibrated probability.

The earlier Persian news classifier is in the Git history. This study changes both language and task. Scores across the two versions are not comparable.
<!-- run -->

## Run summary

**Word + character SVM** led validation with macro F1 of 0.908. The validation target was met. The retained development pool had 7,999 fitting and 2,000 validation messages.

![Validation model scores and routing trade-off](reports/selection.png)

### What reaches the queue?

Across 3,072 retained test messages, forcing a decision gave 90.7% accuracy and 0.907 macro F1. The frozen rule routed **99.9%** automatically, with **90.7%** accuracy on those messages. It left 2 for review and made 285 automatic errors. No reviewer outcome is assumed.

![Correct, wrong and deferred messages](reports/outcomes.png)

The most frequent confusion was `top_up_failed` → `top_up_reverted` (5 messages). These counts cover all predictions before deferral. Check [each intent](reports/queues.csv) before applying a single threshold across teams.

### Data checks

![Message lengths](reports/lengths.png)

[Cleaning](reports/audit.csv) · [Class counts](reports/class_counts.csv) · [Models](reports/models.csv) · [Thresholds](reports/policy.csv) · [Holdout](reports/test.csv) · [Class metrics](reports/intents.csv) · [Confusions](reports/confusions.csv)
