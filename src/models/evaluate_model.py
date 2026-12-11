from sklearn.metrics import roc_auc_score

from src.models.train_model import blend_rank_predictions


def evaluate_oof_models(y_true, oof_preds):
    y_arr = y_true.to_numpy()
    scores = {}

    for model_name, preds in oof_preds.items():
        scores[model_name] = float(roc_auc_score(y_arr, preds))

    oof_blend = blend_rank_predictions(
        oof_preds["HistGB"],
        oof_preds["RandomForest"],
        oof_preds["ExtraTrees"],
    )
    scores["RankBlend"] = float(roc_auc_score(y_arr, oof_blend))

    return scores
