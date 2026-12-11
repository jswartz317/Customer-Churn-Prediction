from src.data.load_data import load_dataset
from src.data.preprocess import prepare_feature_tables
from src.features.build_features import add_domain_features
from src.models.evaluate_model import evaluate_oof_models
from src.models.train_model import run_5fold_training
from src.utils.helper_functions import save_submission

def main():
    train_raw = load_dataset("data/raw/train.csv")
    test_raw = load_dataset("data/raw/test.csv")
    X_full_raw, y_full, X_test_raw, test_ids = prepare_feature_tables(train_raw, test_raw)
    X_full_fe = add_domain_features(X_full_raw)
    X_test_fe = add_domain_features(X_test_raw)
    test_preds, oof_preds = run_5fold_training(
        X_full_fe,
        y_full,
        X_test_fe,
        n_splits=5,
        seed=123,
    )
    scores = evaluate_oof_models(y_full, oof_preds)
    print("\n5-Fold Out-of-Fold ROC AUC:")
    for model_name, auc_score in scores.items():
        print(" ", model_name, ":", round(auc_score, 4))
    out_path = "outputs/submission_5fold_fe.csv"
    sub_df = save_submission(test_ids, test_preds, test_raw, out_path)
    print("\nSaved verified submission to", out_path)
    print("Rows:", len(sub_df), "| Mean Churn:", round(float(sub_df["Churn"].mean()), 4))

if __name__ == "__main__":
    main()
