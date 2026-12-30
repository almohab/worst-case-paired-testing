"""How conservative is the worst-case paired test when the true pairing is known?

Ten standard classifiers are trained on two public benchmark sets that ship with
scikit-learn. Per-case predictions are available here, so the actual exact McNemar
p-value can be compared with the limits computed from the confusion matrices alone.

Needs: pip install scikit-learn numpy
"""
import itertools
import math
import warnings

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
SPLITS = 20


def exact(b, c):
    m = b + c
    if m == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m)


def models(seed):
    s = StandardScaler
    return {
        "logistic regression": make_pipeline(s(), LogisticRegression(max_iter=2000)),
        "linear discriminant": LinearDiscriminantAnalysis(),
        "naive Bayes": GaussianNB(),
        "nearest neighbors": make_pipeline(s(), KNeighborsClassifier(5)),
        "decision tree": DecisionTreeClassifier(random_state=seed),
        "random forest": RandomForestClassifier(200, random_state=seed),
        "extra trees": ExtraTreesClassifier(200, random_state=seed),
        "gradient boosting": HistGradientBoostingClassifier(max_iter=100, random_state=seed),
        "support vector machine": make_pipeline(s(), SVC()),
        "neural network": make_pipeline(s(), MLPClassifier((64,), max_iter=400, random_state=seed)),
    }


def compare(x, y):
    """x, y: boolean 'correct' vectors of two classifiers, given per class."""
    b = c = lo_c = hi_c = d = both = ea = eb = 0
    for u, v in zip(x, y):
        n = len(u)
        b += int((u & ~v).sum())
        c += int((~u & v).sum())
        gap = int(u.sum()) - int(v.sum())
        d += gap
        lo_c += max(0, -gap)
        hi_c += min(n - int(u.sum()), int(v.sum()))
        both += int((~u & ~v).sum())
        ea += n - int(u.sum())
        eb += n - int(v.sum())
    share = both / min(ea, eb) if min(ea, eb) else float("nan")
    return exact(b, c), exact(lo_c + d, lo_c), exact(hi_c + d, hi_c), share


def main():
    wd = load_breast_cancer()
    dg = load_digits()
    sets = {"Breast cancer (569 cases, malignant or benign)": (wd.data, (wd.target == 0).astype(int)),
            "Digit images (1,797 images, odd or even)": (dg.data, dg.target % 2)}
    for title, (x, y) in sets.items():
        rows = {"accuracy": [], "sensitivity": [], "specificity": []}
        acc = []
        for seed in range(SPLITS):
            xa, xb, ya, yb = train_test_split(x, y, test_size=0.5, stratify=y, random_state=seed)
            right = {k: m.fit(xa, ya).predict(xb) == yb for k, m in models(seed).items()}
            acc.append({k: v.mean() for k, v in right.items()})
            pos = yb == 1
            for p, q in itertools.combinations(right, 2):
                u, v = right[p], right[q]
                rows["sensitivity"].append(compare([u[pos]], [v[pos]]))
                rows["specificity"].append(compare([u[~pos]], [v[~pos]]))
                rows["accuracy"].append(compare([u[pos], u[~pos]], [v[pos], v[~pos]]))
        print(f"\n{title}: {len(yb)} test cases, {SPLITS} splits, 10 classifiers")
        print("  mean accuracy from %.3f to %.3f" % (min(np.mean([a[k] for a in acc]) for k in acc[0]),
                                                    max(np.mean([a[k] for a in acc]) for k in acc[0])))
        for k, r in rows.items():
            r = np.array(r)
            act, lo, hi, share = r.T
            assert np.all((lo <= act + 1e-12) & (act <= hi + 1e-12))
            s_act, s_hi = act < 0.05, hi < 0.05
            none = lo >= 0.05
            mid = ~s_hi & ~none
            print(f"  {k:12s} pairs {len(r)}  significant with the true pairing {s_act.sum()}  "
                  f"in the worst case {s_hi.sum()} ({100 * s_hi.sum() / max(1, s_act.sum()):.0f}%)  "
                  f"undetermined {mid.sum()}, of which significant {(s_act & mid).sum()} "
                  f"({100 * (s_act & mid).sum() / max(1, mid.sum()):.0f}%)  "
                  f"shared errors: median {np.nanmedian(share):.2f}, "
                  f"quartiles {np.nanpercentile(share, 25):.2f}-{np.nanpercentile(share, 75):.2f}")


if __name__ == "__main__":
    main()
