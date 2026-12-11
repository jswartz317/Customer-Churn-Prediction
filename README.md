# Customer Churn Prediction

This project predicts whether a customer will churn (continue to pay for a subscription) based on their account and usage data. Early models scored `0.9856` on local validation but only `0.73` to `0.80989` on the test set because the `Payment Delay` column had very different values in `train.csv` compared to `test.csv`. Dropping `Payment Delay` fixed that gap and brought validation (`0.8999`) in line with the test score (`0.89972`). From there, adding four ratio features (`spend_per_tenure`, `spend_per_usage`, `calls_per_tenure`, and `calls_per_spend`) and training `HistGradientBoostingClassifier`, `RandomForestClassifier`, and `ExtraTreesClassifier` across 5 folds raised out-of-fold ROC AUC to `0.9052` (`0.9061` for `HistGB` alone) and created `outputs/submission_5fold_fe.csv`.

## What Each File Does

The `data/` folder stores the raw `train.csv` and `test.csv` files, `notebooks/` holds exploratory notebooks, and `tests/` is for checking the code.

Inside `src/`:
- `data/load_data.py` loads CSV files into pandas DataFrames.
- `data/preprocess.py` drops `CustomerID`, `Churn`, and `Payment Delay`, turns text categories into numbers, fills missing values with the median, and scales the numbers inside each fold.
- `features/build_features.py` creates four ratio features from spend, tenure, usage frequency, and support calls.
- `models/train_model.py` runs 5-fold cross-validation on `HistGB`, `RandomForest`, and `ExtraTrees` and blends their ranked test predictions.
- `models/evaluate_model.py` calculates the out-of-fold ROC AUC scores.
- `visualization/visualize.py` makes bar charts of model scores.
- `utils/helper_functions.py` converts predictions to percentile ranks, checks that the submission file has the right rows and IDs, and saves the CSV.

Finally, `main.py` runs the whole pipeline from start to finish and saves the final predictions to `outputs/submission_5fold_fe.csv`.
