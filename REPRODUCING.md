# Reproduce the supplementary diabetes analyses

These files reproduce the 17-predictor comparison on the original holdout and the sensitivity analysis in which identical predictor patterns stay together. Both comparisons use fixed model configurations. The main notebook contains the original hyperparameter search.

## Run locally

Use Python 3.12. From the folder containing these files, run:

```sh
python -m pip install -r requirements-supplementary.txt
python reproduce_supplementary.py
```

The script downloads the original UCI dataset 891 CSV and writes `supplementary_results.csv`. To use a local download, run `python reproduce_supplementary.py --data data.csv`. Keep the CSV in its published row order.

## Check the output against the paper

| Split | Model | ROC-AUC | Average precision | F1 | Nonzero predictors |
|---|---|---:|---:|---:|---:|
| Original | Full elastic net | 0.8196 | 0.3926 | 0.4413 | 21 |
| Original | Sparse elastic net | 0.8192 | 0.3913 | 0.4411 | 17 |
| Original | Unregularized | 0.8196 | 0.3926 | 0.4413 | 21 |
| Grouped | Full elastic net | 0.8228 | 0.4044 | 0.4441 | 21 |
| Grouped | Sparse elastic net | 0.8224 | 0.4035 | 0.4436 | 18 |
| Grouped | Unregularized | 0.8228 | 0.4045 | 0.4443 | 21 |

The original test partition contains 50,736 records, and 6,836 share a predictor pattern with the training partition. The grouped test partition contains 50,737 records, and zero share a predictor pattern with its training partition.

After an author reruns the script and confirms the results, place these three files next to the original notebook. Add a link in the manuscript's data and code availability section to the repository version that contains them.
