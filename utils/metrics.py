from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score

def calculate_metrics(y_true, y_pred, y_probs):
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_probs[:, 1])
    f1 = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)

    return {
        "accuracy": acc,
        "auc": auc,
        "f1": f1,
        "precision": prec,
        "recall": rec,
    }
