import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from memory.logs import get_all_evaluations


def cal_ece() -> float:
    rows = get_all_evaluations()
    if not rows:
        print("No evaluation data found.")
        return 0.0

    scores, labels = zip(*rows)
    scores = np.array(scores, dtype=float)
    labels = np.array(labels, dtype=float)

    bin_boundaries = np.linspace(0, 1, 11)
    ece = 0.0
    bin_acc = []
    bin_conf = []

    for i in range(10):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        if i < 9:
            in_bin = (scores >= bin_lower) & (scores < bin_upper)
        else:
            in_bin = (scores >= bin_lower) & (scores <= bin_upper)

        bin_count = np.sum(in_bin)

        if bin_count > 0:
            bin_accuracy = np.mean(labels[in_bin])
            bin_confidence = np.mean(scores[in_bin])
            weight = bin_count / len(scores)
            ece += weight * np.abs(bin_confidence - bin_accuracy)
            bin_acc.append(bin_accuracy)
            bin_conf.append(bin_confidence)
            print(f"Bin {i + 1} | Conf: {bin_confidence:.4f} | Acc: {bin_accuracy:.4f}")

    print(f"\nFinal ECE: {ece:.4f}")
    diagram(bin_acc, bin_conf)
    return ece


def diagram(bin_acc: list, bin_conf: list) -> None:
    plt.figure(figsize=(6, 6))
    sns.barplot(x=bin_conf, y=bin_acc, color="steelblue", label="Accuracy")
    plt.plot([0, 1], [0, 1], linestyle="--", color="red", label="Perfect calibration")
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title("Reliability Diagram")
    plt.legend()
    plt.tight_layout()
    plt.show()
