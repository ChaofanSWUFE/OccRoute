from __future__ import annotations
import itertools
import math
from typing import Sequence, Any
import numpy as np


def pairwise_metrics(
    true_labels: Sequence[str], predicted_labels: Sequence[int]
) -> dict[str, Any]:
    true_labels = list(true_labels)
    predicted_labels = list(predicted_labels)
    if len(true_labels) != len(predicted_labels):
        raise ValueError("label lengths do not match")

    tp = fp = fn = tn = 0
    for left, right in itertools.combinations(range(len(true_labels)), 2):
        true_same = true_labels[left] == true_labels[right]
        predicted_same = predicted_labels[left] == predicted_labels[right]
        if true_same and predicted_same:
            tp += 1
        elif not true_same and predicted_same:
            fp += 1
        elif true_same and not predicted_same:
            fn += 1
        else:
            tn += 1
    denominator = 2 * tp + fp + fn
    pairwise_f1 = 0.0 if denominator == 0 else 2 * tp / denominator
    false_merge_rate = fp / (fp + tn) if fp + tn else 0.0
    false_split_rate = fn / (fn + tp) if fn + tp else 0.0

    true_values = list(dict.fromkeys(true_labels))
    predicted_values = list(dict.fromkeys(predicted_labels))
    table = np.zeros((len(true_values), len(predicted_values)), dtype=np.int64)
    for true, predicted in zip(true_labels, predicted_labels):
        table[true_values.index(true), predicted_values.index(predicted)] += 1

    def combinations2(values: np.ndarray) -> float:
        return float(np.sum(values * (values - 1) / 2))

    total_pairs = len(true_labels) * (len(true_labels) - 1) / 2
    sum_cells = combinations2(table)
    sum_rows = combinations2(table.sum(axis=1))
    sum_columns = combinations2(table.sum(axis=0))
    expected = 0.0 if total_pairs == 0 else sum_rows * sum_columns / total_pairs
    maximum = 0.5 * (sum_rows + sum_columns)
    adjusted_rand = (
        1.0 if maximum == expected else (sum_cells - expected) / (maximum - expected)
    )

    probabilities = table / max(1, table.sum())
    row_probabilities = probabilities.sum(axis=1)
    column_probabilities = probabilities.sum(axis=0)
    mutual_information = 0.0
    for row in range(table.shape[0]):
        for column in range(table.shape[1]):
            probability = probabilities[row, column]
            if probability > 0.0:
                mutual_information += probability * math.log(
                    probability
                    / (row_probabilities[row] * column_probabilities[column])
                )
    true_entropy = -sum(
        value * math.log(value) for value in row_probabilities if value > 0.0
    )
    predicted_entropy = -sum(
        value * math.log(value) for value in column_probabilities if value > 0.0
    )
    normalized_mi = (
        1.0
        if true_entropy == 0.0 and predicted_entropy == 0.0
        else mutual_information
        / max(math.sqrt(true_entropy * predicted_entropy), 1e-12)
    )
    exact_partition = fp == 0 and fn == 0
    return {
        "pairwise_f1": float(pairwise_f1),
        "adjusted_rand_index": float(adjusted_rand),
        "normalized_mutual_information": float(normalized_mi),
        "false_merge_count": fp,
        "false_split_count": fn,
        "false_merge_rate": float(false_merge_rate),
        "false_split_rate": float(false_split_rate),
        "exact_partition": bool(exact_partition),
        "copy_count": len(set(predicted_labels)),
    }
