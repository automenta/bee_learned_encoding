import json
import math
import statistics
from collections import defaultdict

def save_results(results, filename="results.json"):
    """Saves a dictionary of results to a JSON file."""
    with open(filename, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {filename}")


def calculate_f1_score(y_true, y_pred, num_classes):
    """Calculates macro F1 score."""
    f1s = []
    for c in range(num_classes):
        tp = sum((p == c and t == c) for p, t in zip(y_pred, y_true))
        fp = sum((p == c and t != c) for p, t in zip(y_pred, y_true))
        fn = sum((p != c and t == c) for p, t in zip(y_pred, y_true))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0

        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        f1s.append(f1)

    return statistics.mean(f1s)


def calculate_cohens_d(x, y):
    """Calculates Cohen's d for independent samples."""
    nx, ny = len(x), len(y)
    dof = nx + ny - 2

    mean_x, mean_y = statistics.mean(x), statistics.mean(y)
    sd_pooled = math.sqrt(((nx - 1) * statistics.stdev(x) ** 2 + (ny - 1) * statistics.stdev(y) ** 2) / dof)

    return (mean_x - mean_y) / sd_pooled if sd_pooled != 0 else 0


def calculate_paired_t_test(x, y):
    """Calculates the t-statistic for a paired t-test."""
    if len(x) != len(y):
        raise ValueError("Paired samples must have the same size.")

    diffs = [xi - yi for xi, yi in zip(x, y)]
    n = len(diffs)
    mean_diff = statistics.mean(diffs)
    std_diff = statistics.stdev(diffs)

    return mean_diff / (std_diff / math.sqrt(n)) if std_diff != 0 else 0


# ------------------- Performance Measurement -------------------
import time
import resource

def start_timer():
    """Returns the current time."""
    return time.time()

def end_timer(start_time):
    """Returns the elapsed time since start_time."""
    return time.time() - start_time

def get_peak_memory_usage():
    """Returns the peak memory usage in MB."""
    # The value is in kilobytes, so we convert to MB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
