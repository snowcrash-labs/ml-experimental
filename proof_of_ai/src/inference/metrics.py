from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def calculate_metrics(predictions, optional_file_filter=None):
    """Calculate accuracy, F1 score, precision and recall from predictions"""
    true_labels = []
    pred_labels = []
    incorrect_human = []
    incorrect_ai = []
    correct_human = []
    correct_ai = []

    for _, row in predictions.iterrows():
        if row.true_label is None or row.human_probability is None:
            continue

        # Skip if file doesn't match filter
        if optional_file_filter and optional_file_filter not in row.file:
            continue

        true_label = 1 if row.true_label == "ai" else 0
        pred_label = 1 if not row.is_human else 0

        true_labels.append(true_label)
        pred_labels.append(pred_label)

        if true_label != pred_label:
            if true_label == 0:  # human misclassified as AI
                incorrect_human.append(f"{row.file} {row.human_probability}")
            else:  # AI misclassified as human
                incorrect_ai.append(f"{row.file} {row.human_probability}")
        else:
            if true_label == 0:
                correct_human.append(f"{row.file} {row.human_probability}")
            else:
                correct_ai.append(f"{row.file} {row.human_probability}")

    if not true_labels:
        return {
            "accuracy": None,
            "f1": None,
            "precision": None,
            "recall": None,
            "total_samples": 0,
            "processed_samples": 0,
            "true_positives": 0,
            "true_negatives": 0,
            "false_positives": 0,
            "false_negatives": 0,
        }

    # Calculate confusion matrix values
    true_positives = sum((t == 1 and p == 1) for t, p in zip(true_labels, pred_labels))
    true_negatives = sum((t == 0 and p == 0) for t, p in zip(true_labels, pred_labels))
    false_positives = sum((t == 0 and p == 1) for t, p in zip(true_labels, pred_labels))
    false_negatives = sum((t == 1 and p == 0) for t, p in zip(true_labels, pred_labels))

    print(f"correct human predictions: {correct_human}")
    print(f"correct ai predictions: {correct_ai}")
    print(f"incorrect human predictions: {incorrect_human}")
    print(f"incorrect ai predictions: {incorrect_ai}")

    return {
        "accuracy": accuracy_score(true_labels, pred_labels),
        "f1": f1_score(true_labels, pred_labels),
        "precision": precision_score(true_labels, pred_labels),
        "recall": recall_score(true_labels, pred_labels),
        "total_samples": len(predictions),
        "processed_samples": len(true_labels),
        "true_positives": true_positives,
        "true_negatives": true_negatives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }
