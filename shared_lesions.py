"""Find test images that show a lesion also present in the training or validation folder.

Folder layout: DATA/train, DATA/val, DATA/test, each with benign/ and malignant/.
Usage: python shared_lesions.py DATA [output.csv]
Compares every test image with every other image and writes all pairs with at least 8
local features that agree on one shift, rotation and scale. Every pair listed must be
inspected by eye: images can also match through a measuring scale or a hair.
Takes 10 to 40 minutes on a laptop. Needs: numpy, opencv-python 4.4 or later.
"""
import csv
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

FEATURE = {}


def listing(data, *parts):
    return [f"{p}/{c}/{f}" for p in parts for c in ("benign", "malignant")
            for f in sorted(os.listdir(os.path.join(data, p, c)))]


def load(data):
    cv2.setNumThreads(1)
    sift, clahe = cv2.SIFT_create(), cv2.createCLAHE(2.0, (8, 8))
    for f in listing(data, "test", "train", "val"):
        g = cv2.imread(os.path.join(data, f), cv2.IMREAD_GRAYSCALE)
        k, d = sift.detectAndCompute(clahe.apply(g), None)
        FEATURE[f] = np.float32([p.pt for p in k]), d


def matches(a, b):
    """Number of local features consistent with one shift, rotation and scale."""
    (ka, da), (kb, db) = FEATURE[a], FEATURE[b]
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0
    good = [m[0] for m in cv2.BFMatcher().knnMatch(da, db, k=2)
            if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < 8:
        return 0
    cv2.setRNGSeed(0)
    H, mask = cv2.estimateAffinePartial2D(ka[[m.queryIdx for m in good]], kb[[m.trainIdx for m in good]],
                                          ransacReprojThreshold=4)
    if H is None or not 0.4 < np.hypot(H[0, 0], H[1, 0]) < 2.5:
        return 0
    return int(mask.sum())


def one(f):
    found = [(f, g, matches(f, g)) for g in FEATURE if g != f and not (g.startswith("test/") and g < f)]
    return [r for r in found if r[2] >= 8]


def main(data, output="shared_lesions_candidates.csv"):
    with Pool(os.cpu_count(), load, (data,)) as pool:
        rows = [r for part in pool.imap_unordered(one, listing(data, "test"), 4) for r in part]
    rows.sort(key=lambda r: (-r[2], r[0], r[1]))
    with open(output, "w", newline="") as fh:
        csv.writer(fh).writerows([("test_image", "matching_image", "matched_features"), *rows])
    print(len(rows), "candidate pairs written to", output)
    return rows


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
