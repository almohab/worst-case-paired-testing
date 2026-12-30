"""Worst-case paired testing of two classifiers from their confusion matrices.

McNemar's exact test needs the number of test images on which two classifiers
disagree. Two confusion matrices do not give that number, but they limit it.
This script returns the smallest and largest exact two-sided McNemar p-value
over every pairing of per-image results that fits both matrices.

Requires Python 3.8 or later and no other package.

Usage
    python paired_bounds.py                      run the checks and print the tables
    python paired_bounds.py TP TN TP TN N1 N0    compare two classifiers
        first pair: classifier A, second pair: classifier B
        N1: malignant (positive) images, N0: benign (negative) images
    Example (ResNet50 against DenseNet201):
        python paired_bounds.py 266 320 229 320 300 360
"""
import itertools
import math
import sys
from fractions import Fraction

N1, N0 = 300, 360  # malignant and benign images in the 660-image test folder

# Percentages reported by Dagnaw et al. (2024):
# accuracy, precision, sensitivity, F1-score, specificity.
PUBLISHED = {
    "ViT-base": (88.6, 88.6, 86.0, 87.3, 90.8),
    "ViT-large": (88.6, 89.2, 85.3, 87.2, 91.3),
    "Swin-small": (87.7, 89.5, 82.6, 85.9, 91.9),
    "Swin-base": (87.8, 86.6, 86.6, 86.6, 88.8),
    "Swin-tiny": (87.7, 90.1, 82.0, 85.8, 92.5),
    "VGG19": (85.6, 81.9, 87.7, 84.7, 83.9),
    "ResNet18": (82.4, 80.5, 81.0, 80.7, 83.6),
    "ResNet50": (88.8, 86.9, 88.6, 87.8, 88.9),
    "DenseNet201": (83.2, 85.1, 76.3, 80.5, 88.9),
    "MobileNetV2": (85.3, 83.5, 84.3, 83.9, 86.1),
}


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value for discordant counts b and c."""
    m = b + c
    if m == 0:
        return 1.0
    tail = sum(math.comb(m, i) for i in range(min(b, c) + 1))
    return min(1.0, float(Fraction(2 * tail, 2 ** m)))


def limits(correct_a, correct_b, n):
    """Net gap d and the smallest and largest c (A wrong, B right) in one class."""
    d = correct_a - correct_b
    return d, max(0, -d), min(n - correct_a, correct_b)


def p_range(a, b, metric="accuracy", n1=N1, n0=N0):
    """Return (net gap, smallest p, largest p) for A minus B."""
    strata = {
        "sensitivity": [(a[0], b[0], n1)],
        "specificity": [(a[1], b[1], n0)],
        "accuracy": [(a[0], b[0], n1), (a[1], b[1], n0)],
    }[metric]
    d = low = high = 0
    for xa, xb, n in strata:
        gap, c_min, c_max = limits(xa, xb, n)
        d, low, high = d + gap, low + c_min, high + c_max
    return d, mcnemar_exact(low + d, low), mcnemar_exact(high + d, high)


def worst_case_ci(a, b, metric="accuracy", n1=N1, n0=N0, z=1.959964):
    """Wald 95% interval of the paired difference at maximum discordance (points)."""
    parts = {"sensitivity": [0], "specificity": [1], "accuracy": [0, 1]}[metric]
    size = (n1, n0)
    d = c = n = 0
    for k in parts:
        gap, _, c_max = limits(a[k], b[k], size[k])
        d, c, n = d + gap, c + c_max, n + size[k]
    se = math.sqrt(2 * c + d - d * d / n) / n
    return 100 * (d / n - z * se), 100 * (d / n + z * se)


def reconstruct(acc, prec, sens, f1, spec, n1=N1, n0=N0, tol=0.1):
    """Every (TP, TN) that agrees with all five percentages to within tol."""
    out = []
    for tp in range(n1 + 1):
        if abs(100 * tp / n1 - sens) >= tol:
            continue
        for tn in range(n0 + 1):
            if abs(100 * tn / n0 - spec) >= tol:
                continue
            fp, fn = n0 - tn, n1 - tp
            derived = (
                (100 * (tp + tn) / (n1 + n0), acc),
                (100 * tp / (tp + fp), prec),
                (200 * tp / (2 * tp + fp + fn), f1),
            )
            if all(abs(x - y) < tol for x, y in derived):
                out.append((tp, tn))
    return out


def verdict(p_low, p_high, alpha=0.05):
    if p_high < alpha:
        return "separated"
    return "not separable" if p_low >= alpha else "undetermined"


def holm_count(p_values, alpha=0.05):
    kept = 0
    for rank, p in enumerate(sorted(p_values)):
        if p > alpha / (len(p_values) - rank):
            break
        kept += 1
    return kept


def guaranteed_gap(n, accuracy, alpha=0.05):
    """Smallest net gap (images) significant for every pairing."""
    errors, d = round(n * (1 - accuracy)), 1
    while mcnemar_exact(errors + d, errors) >= alpha:
        d += 1
    return d


def self_check():
    """Compare the closed-form limits with full enumeration on small test sets."""
    checked = 0
    for n in range(1, 31):
        for xa in range(n + 1):
            for xb in range(n + 1):
                d, low, high = limits(xa, xb, n)
                ps = [mcnemar_exact(c + d, c) for c in range(low, high + 1)]
                assert abs(min(ps) - ps[0]) < 1e-12 and abs(max(ps) - ps[-1]) < 1e-12
                if xa + xb >= n:  # closed form: binomial test on the error counts
                    assert abs(ps[-1] - mcnemar_exact(n - xb, n - xa)) < 1e-12
                checked += 1
    return checked


def main():
    if len(sys.argv) == 7:
        tpa, tna, tpb, tnb, n1, n0 = map(int, sys.argv[1:])
        if not (0 <= tpa <= n1 and 0 <= tpb <= n1 and 0 <= tna <= n0 and 0 <= tnb <= n0):
            sys.exit("Counts must lie between 0 and the class sizes.")
        for metric in ("accuracy", "sensitivity", "specificity"):
            d, lo, hi = p_range((tpa, tna), (tpb, tnb), metric, n1, n0)
            ci = worst_case_ci((tpa, tna), (tpb, tnb), metric, n1, n0)
            print(f"{metric:12s} net gap {d:+d} images  p {lo:.3g} to {hi:.3g}  "
                  f"{verdict(lo, hi)}  worst-case 95% CI {ci[0]:.1f} to {ci[1]:.1f} points")
        return
    if len(sys.argv) != 1:
        sys.exit(__doc__)

    print("Enumeration check passed for", self_check(), "pairs of classifiers\n")
    nets = {}
    print("Reconstructed matrices (TP, TN):")
    for name, reported in PUBLISHED.items():
        found = reconstruct(*reported)
        assert len(found) == 1, name
        nets[name] = found[0]
        print(f"  {name:12s}", found[0])
    print("\nPairwise verdicts over", len(nets), "networks")
    for metric in ("accuracy", "sensitivity", "specificity"):
        res = [p_range(nets[a], nets[b], metric) for a, b in itertools.combinations(nets, 2)]
        v = [verdict(lo, hi) for _, lo, hi in res]
        print(f"  {metric:12s} pairs {len(res)}  separated {v.count('separated')}  "
              f"undetermined {v.count('undetermined')}  not separable {v.count('not separable')}  "
              f"separated after Holm {holm_count([hi for _, _, hi in res])}")
    print("\nNet gap (images) significant for every pairing")
    for n in (200, 660, 1000, 2000, 5000, 10000):
        print(f"  n = {n:5d}", {a: guaranteed_gap(n, a) for a in (0.80, 0.85, 0.90, 0.95)})


if __name__ == "__main__":
    main()
