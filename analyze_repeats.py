"""Analyse the predictions saved by repeat_training.py (Secs. 3.4, 3.5, and 3.7 of the article).

Usage: python analyze_repeats.py repeat_predictions.csv shared_lesions.csv
       (the first argument can also be the output folder of repeat_training.py)
Every run in the folder is used. All tests use the 660 test images at the 0.5 threshold.
Writes repeat_results.json and prints the same numbers:
  1. mean and standard deviation over seeds of each network, with and without shared lesions,
     and at a threshold chosen on the validation images (highest threshold with at least
     90% validation sensitivity);
  2. the actual exact McNemar test against its worst-case limits for each pair of networks
     trained with the same seed;
  3. variation between runs of one network, and stability of the ranking over seeds;
  4. results on test images with and without a lesion shared with the training folder.
Needs: numpy, scipy.
"""
import csv
import glob
import itertools
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import binomtest, rankdata

MEASURES = ("accuracy", "sensitivity", "specificity")


def read(folder):
    runs = {}
    if os.path.isfile(folder):  # one table with a column "network seed k" for each run
        with open(folder, newline="") as fh:
            rows = list(csv.DictReader(fh))
        for column in [c for c in rows[0] if " seed " in c]:
            net, seed = column.rsplit(" seed ", 1)
            part = {}
            for p in ("val", "test"):
                r = sorted((x["image"], int(x["malignant"]), float(x[column])) for x in rows if x["part"] == p)
                part[p] = ([x[0] for x in r], np.array([x[1] for x in r]), np.array([x[2] for x in r]))
            runs[net, int(seed)] = part
        return runs
    for path in sorted(glob.glob(os.path.join(folder, "*_seed*.csv"))):
        with open(path[:-3] + "json") as fh:
            info = json.load(fh)
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        part = {}
        for p in ("val", "test"):
            r = sorted((x["image"], int(x["malignant"]), float(x["probability"])) for x in rows if x["part"] == p)
            part[p] = ([x[0] for x in r], np.array([x[1] for x in r]), np.array([x[2] for x in r]))
        runs[info["network"], info["seed"]] = part
    return runs


def auc(y, p):
    n1 = y.sum()
    return (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def measures(y, h):
    return [100 * (h == y).mean(), 100 * h[y == 1].mean(), 100 * (1 - h[y == 0].mean())]


def exact(only_a, only_b):
    return float(binomtest(only_a, only_a + only_b).pvalue) if only_a + only_b else 1.0


def limits(a, b, measure, n1, n0):
    """Smallest and largest McNemar p-value for two (true positive, true negative) counts."""
    parts = [(a[0], b[0], n1), (a[1], b[1], n0)]
    parts = {"accuracy": parts, "sensitivity": parts[:1], "specificity": parts[1:]}[measure]
    least = [(max(x - z, 0), max(z - x, 0)) for x, z, _ in parts]
    most = [(min(x, n - z), min(z, n - x)) for x, z, n in parts]
    ends = [exact(*map(sum, zip(*least))), exact(*map(sum, zip(*most)))]
    return min(ends), max(ends)


def performance(runs, keep):
    base, tuned = defaultdict(list), defaultdict(list)
    for (net, seed), part in runs.items():
        names, y, p = part["test"]
        k = np.array([keep(n) for n in names])
        _, yv, pv = part["val"]
        cut = np.sort(pv[yv == 1])[::-1][int(np.ceil(0.9 * (yv == 1).sum())) - 1]
        base[net].append(measures(y[k], p[k] > 0.5) + [100 * auc(y[k], p[k])])
        tuned[net].append(measures(y[k], p[k] >= cut))
    ms = lambda v: [[round(float(a), 3), round(float(b), 3)] for a, b in zip(np.mean(v, 0), np.std(v, 0, ddof=1))]
    return {n: {"runs": np.round(base[n], 2).tolist(), "at 0.5": ms(base[n]), "validation threshold": ms(tuned[n])} for n in base}


def compare(correct, y, pairs):
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    out = []
    for a, b in pairs:
        ca, cb = correct[a], correct[b]
        t = [(int(c[y == 1].sum()), int(c[y == 0].sum())) for c in (ca, cb)]
        rec = {"a": a, "b": b, "shared error": float((~ca & ~cb).sum() / min((~ca).sum(), (~cb).sum()))}
        for m, sel in zip(MEASURES, (y >= 0, y == 1, y == 0)):
            only_a, only_b = int((ca & ~cb & sel).sum()), int((cb & ~ca & sel).sum())
            p = exact(only_a, only_b)
            lo, hi = limits(*t, m, n1, n0)
            assert lo - 1e-9 <= p <= hi + 1e-9
            rec[m] = {"net": only_a - only_b, "discordant": only_a + only_b, "p": p, "low": lo, "high": hi}
        out.append(rec)
    return out


def holm(ps):
    kept = 0
    for r, p in enumerate(sorted(ps)):
        if p > 0.05 / (len(ps) - r):
            break
        kept += 1
    return kept


def main(folder, shared_file):
    runs = read(folder)
    with open(shared_file, newline="") as fh:
        shared = {r["test_image"].split("/", 1)[1]: r["closest_matching_image"].split("/")[0] for r in csv.DictReader(fh)}
    nets, seeds = sorted({n for n, _ in runs}), sorted({s for _, s in runs})
    names, y, _ = next(iter(runs.values()))["test"]
    assert all(r["test"][0] == names for r in runs.values()) and set(shared) <= set(names)
    correct = {k: (r["test"][2] > 0.5) == (r["test"][1] == 1) for k, r in runs.items()}
    out = {"runs": len(runs), "all": performance(runs, lambda n: True), "without shared": performance(runs, lambda n: n not in shared)}

    same = compare(correct, y, [((a, s), (b, s)) for s in seeds for a, b in itertools.combinations(nets, 2)])
    summary = {}
    for m in MEASURES:
        v = [r[m] for r in same]
        und = [x for x in v if x["low"] < 0.05 <= x["high"]]
        summary[m] = {"pairs": len(v), "actual significant": sum(x["p"] < 0.05 for x in v), "separated": sum(x["high"] < 0.05 for x in v),
                      "undetermined": len(und), "undetermined, significant": sum(x["p"] < 0.05 for x in und),
                      "not separable": sum(x["low"] >= 0.05 for x in v),
                      "Holm per seed, actual / worst": [[holm([r[m][q] for r in same if r["a"][1] == s]) for q in ("p", "high")] for s in seeds]}
    e = [100 * r["shared error"] for r in same]
    summary["shared error median, min, max"] = [round(float(f(e)), 1) for f in (np.median, min, max)]
    out["pairs, same seed"], out["pair list"] = summary, same

    within = compare(correct, y, [((n, s), (n, t)) for n in nets for s, t in itertools.combinations(seeds, 2)])
    out["same network, two seeds"] = {
        "pairs": len(within), "discordant median, min, max": [float(f([r["accuracy"]["discordant"] for r in within])) for f in (np.median, min, max)],
        "significant": {m: sum(r[m]["p"] < 0.05 for r in within) for m in MEASURES}, "separated": {m: sum(r[m]["high"] < 0.05 for r in within) for m in MEASURES},
        "largest net": {m: max(abs(r[m]["net"]) for r in within) for m in MEASURES}}
    acc = {k: int(c.sum()) for k, c in correct.items()}
    sens = {k: int(c[y == 1].sum()) for k, c in correct.items()}
    spec = {k: int(c[y == 0].sum()) for k, c in correct.items()}
    out["ranking by seed"] = {s: sorted(((n, acc[n, s]) for n in nets), key=lambda x: -x[1]) for s in seeds}
    stab = {}
    for m, cnt in zip(MEASURES, (acc, sens, spec)):
        signs = {(a, b): [int(np.sign(cnt[a, s] - cnt[b, s])) for s in seeds] for a, b in itertools.combinations(nets, 2)}
        sep = Counter((r["a"][0], r["b"][0]) for r in same if r[m]["high"] < 0.05)
        sig = Counter((r["a"][0], r["b"][0]) for r in same if r[m]["p"] < 0.05)
        stab[m] = {"network pairs": len(signs), "same order in all seeds": sum(abs(sum(v)) == len(seeds) for v in signs.values()),
                   "separated in k seeds": dict(Counter(sep[p] for p in signs)), "actual significant in k seeds": dict(Counter(sig[p] for p in signs)),
                   "separated in some seed but order reversed in another": [p for p in signs if sep[p] and {1, -1} <= set(signs[p])]}
    out["stability"] = stab

    group = np.array([shared.get(n, "none") for n in names])
    mean = np.mean([correct[k] for k in runs], 0)
    rng = np.random.default_rng(1)
    eff = {}
    for label, c in (("malignant", 1), ("benign", 0)):
        a, b = mean[(y == c) & (group != "none")], mean[(y == c) & (group == "none")]
        boot = rng.choice(a, (20000, len(a))).mean(1) - rng.choice(b, (20000, len(b))).mean(1)
        eff[label] = {"images": [len(a), len(b)], "correct %, shared and other": [100 * a.mean(), 100 * b.mean()],
                      "difference, 95% bootstrap over images": [100 * (a.mean() - b.mean()), *(100 * np.percentile(boot, [2.5, 97.5]))],
                      "match in train / val": [[int(((y == c) & (group == g)).sum()), 100 * float(mean[(y == c) & (group == g)].mean())] for g in ("train", "val")],
                      "by network": {n: [round(100 * float(np.mean([correct[n, s][(y == c) & q].mean() for s in seeds])), 1) for q in (group != "none", group == "none")] for n in nets}}
    out["shared lesions"] = eff
    out["images wrong in every run / right in every run"] = [int((mean == 0).sum()), int((mean == 1).sum())]
    with open("repeat_results.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    for k, v in out.items():
        if k != "pair list":
            print(k, json.dumps(v, default=str) if not isinstance(v, dict) else "")
            if isinstance(v, dict):
                for a, b in v.items():
                    print("  ", a, json.dumps(b, default=float))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
