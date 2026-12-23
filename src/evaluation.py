from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, precision_recall_curve, auc

def evaluate_model(model, X_data, y_true):
    y_pred = model.predict(X_data)
    y_probs = model.predict_proba(X_data)[:, 1]

    precision_curve, recall_curve, _ = precision_recall_curve(
        y_true,
        y_probs
    )
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1-score': f1_score(y_true, y_pred),
        'ROC-AUC': roc_auc_score(y_true, y_probs),
        'PR-AUC': auc(recall_curve, precision_curve)
    }
    return metrics


def pr_auc_scorer(estimator, X, y):
    y_probs = estimator.predict_proba(X)[:, 1]

    precision, recall, _ = precision_recall_curve(y, y_probs)

    return auc(recall, precision)