import matplotlib.pyplot as plt

def plot_model_scores(scores, save_path=None):
    names = list(scores.keys())
    values = list(scores.values())
    plt.figure(figsize=(7, 4))
    plt.bar(names, values)
    plt.ylim(0.85, 0.92)
    plt.ylabel("ROC AUC")
    plt.title("5-Fold Out-of-Fold ROC AUC")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close()
