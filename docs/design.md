# Evaluation protocol

Keep the official test set separate. Collapse exact matches after normalisation, retaining the first occurrence. Remove test text already present in development. Split retained development rows 80/20 with stratification and seed 42. The audit charges pre-split development exclusions to the training row. This protocol can differ from leaderboard evaluation.

Compare complement naive Bayes, word SVM and word plus character SVM by validation macro F1. Each vocabulary is fitted on training text only. Do not refit the winner before applying its margin cutoff.

On validation, try 46 empirical quantiles from zero through 90%. Maximise coverage subject to 90% conditional accuracy. Ties stay together. If the target fails, flag the fallback. A single test measures transfer to unseen messages. The validation target is a scenario choice, not a service guarantee. A live system would need time-based monitoring, out-of-scope examples and actual costs for review.
