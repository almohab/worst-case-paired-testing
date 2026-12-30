"""Repeat the seven training recipes of the study with several random seeds.

The recipes follow the original notebooks (same augmentation, layers, callbacks and
epoch budgets). Rules fixed before the first run:
  - every finished run is reported; no run is selected or discarded;
  - the epoch budget of each network is the one of the originally reported run;
  - test images are scored once, after training has ended, at the 0.5 threshold.

Folder layout: DATA/train, DATA/val, DATA/test, each with benign/ and malignant/.
Usage: python repeat_training.py DATA OUTPUT [seed ...]      (default seeds 1 2 3)
Finished runs are skipped, so the script can be stopped and started again.
Needs: tensorflow, opencv-python, scipy
"""
import csv
import json
import os
import subprocess
import sys
import time
import urllib.request

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np

WEIGHTS = {
    "DenseNet121": "https://github.com/keras-team/keras-applications/releases/download/densenet/densenet121_weights_tf_dim_ordering_tf_kernels_notop.h5",
    "VGG16": "https://github.com/fchollet/deep-learning-models/releases/download/v0.1/vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5",
    "Xception": "https://github.com/fchollet/deep-learning-models/releases/download/v0.4/xception_weights_tf_dim_ordering_tf_kernels_notop.h5",
    "InceptionV3": "https://github.com/fchollet/deep-learning-models/releases/download/v0.5/inception_v3_weights_tf_dim_ordering_tf_kernels_notop.h5",
}
SHIFT = dict(rotation_range=30, zoom_range=0.2, width_shift_range=0.1, height_shift_range=0.1,
             horizontal_flip=True, fill_mode="nearest")
# order: quickest first, so that partial results appear early
RECIPES = {
    "MobileNetV2": dict(size=150, batch=32, epochs=50, lr=1e-4, aug=SHIFT, factor=0.1, min_lr=1e-5),
    "Custom CNN": dict(size=150, batch=32, epochs=10, lr=1e-3, aug=SHIFT, factor=0.1, min_lr=1e-5),
    "DenseNet121": dict(size=224, batch=16, epochs=50, lr=1e-4, factor=0.3, stop=("val_loss", 6), weighted=True,
                        aug=dict(rotation_range=25, zoom_range=0.2, horizontal_flip=True)),
    "Xception": dict(size=224, batch=32, epochs=10, lr=1e-3, factor=0.2, stop=("val_loss", 5),
                     aug=dict(rotation_range=20, width_shift_range=0.2, height_shift_range=0.2,
                              zoom_range=0.2, horizontal_flip=True)),
    "InceptionV3": dict(size=299, batch=32, epochs=10, lr=1e-4,
                        aug=dict(rotation_range=15, zoom_range=0.15, horizontal_flip=True)),
    "VGG16 (frozen)": dict(size=150, batch=32, epochs=24, lr=1e-4, aug=SHIFT, factor=0.1, min_lr=1e-6,
                           stop=("val_accuracy", 5)),
    "VGG16 (fine-tuned)": dict(size=224, batch=16, epochs=20, lr=1e-4, factor=0.3, stop=("val_loss", 5), weighted=True,
                               aug=dict(rotation_range=30, zoom_range=0.2, horizontal_flip=True,
                                        brightness_range=[0.8, 1.2])),
}


def pretrained(name, size, folder, mobilenet_model=None, return_whole=False):
    import tensorflow as tf
    A = tf.keras.applications
    shape = (size, size, 3)
    if name == "MobileNetV2":
        base = A.MobileNetV2(include_top=False, weights=None if mobilenet_model else "imagenet", input_shape=shape)
        if mobilenet_model:  # ImageNet weights read from a saved model whose backbone was never trained
            import tempfile
            import zipfile
            L = tf.keras.layers
            whole = tf.keras.Sequential([base, L.GlobalAveragePooling2D(), L.Dense(256, activation="relu"),
                                         L.Dropout(0.5), L.Dense(1, activation="sigmoid")])
            with tempfile.TemporaryDirectory() as tmp:
                whole.load_weights(zipfile.ZipFile(mobilenet_model).extract("model.weights.h5", tmp))
            if return_whole:
                return whole
        return base
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, os.path.basename(WEIGHTS[name]))
    if not os.path.exists(path):
        urllib.request.urlretrieve(WEIGHTS[name], path + ".part")
        os.replace(path + ".part", path)
    return getattr(A, name)(include_top=False, weights=path, input_shape=shape)


def build(name, r, folder, mobilenet_model):
    import tensorflow as tf
    L = tf.keras.layers
    if name == "Custom CNN":
        inp = tf.keras.Input((r["size"], r["size"], 3))
        x = L.MaxPooling2D()(L.Conv2D(64, 3, activation="relu")(inp))
        x = L.MaxPooling2D()(L.Conv2D(128, 3, activation="relu")(x))
        x = L.Dropout(0.5)(L.Dense(128, activation="relu")(L.Flatten()(x)))
    else:
        base = pretrained(name.split(" ")[0], r["size"], folder, mobilenet_model)
        if name in ("VGG16 (fine-tuned)", "DenseNet121", "InceptionV3"):
            base.trainable = True
            for layer in base.layers[:-(4 if name.startswith("VGG") else 30)]:
                layer.trainable = False
        else:
            base.trainable = False
        inp, x = base.input, base.output
        if name == "VGG16 (frozen)":
            x = L.Dropout(0.5)(L.Dense(512, activation="relu")(L.Flatten()(x)))
        elif name == "Xception":
            x = L.Dropout(0.5)(L.GlobalAveragePooling2D()(x))
            x = L.Dropout(0.3)(L.Dense(128, activation="relu")(x))
        else:
            x = L.Dropout(0.5)(L.Dense(256, activation="relu")(L.GlobalAveragePooling2D()(x)))
            if name == "InceptionV3":
                x = L.Dropout(0.3)(L.Dense(128, activation="relu")(x))
    model = tf.keras.Model(inp, L.Dense(1, activation="sigmoid")(x))
    model.compile(tf.keras.optimizers.Adam(r["lr"]), "binary_crossentropy", metrics=["accuracy"])
    return model


def sources(name, r, data, seed):
    """Training, validation and test iterators, as in the original notebooks."""
    import tensorflow as tf
    Gen = tf.keras.preprocessing.image.ImageDataGenerator
    if name in ("Custom CNN", "VGG16 (frozen)"):  # arrays read with OpenCV: blue-green-red channel order
        import cv2

        def load(part):
            x, y, names = [], [], []
            for label, c in enumerate(("benign", "malignant")):
                folder = os.path.join(data, part, c)
                for f in sorted(os.listdir(folder)):
                    x.append(cv2.resize(cv2.imread(os.path.join(folder, f)), (r["size"], r["size"])))
                    y.append(label)
                    names.append(f"{c}/{f}")
            return np.asarray(x), np.asarray(y, "float32"), names

        xt, yt, _ = load("train")
        out = [Gen(rescale=1.0 / 255, **r["aug"]).flow(xt, yt, batch_size=r["batch"], seed=seed)]
        info = {}
        for part in ("val", "test"):
            x, y, names = load(part)
            out.append(tf.data.Dataset.from_tensor_slices((x, y)).batch(r["batch"]).map(
                lambda a, b: (tf.cast(a, tf.float32) / 255.0, b)))
            info[part] = (y.astype(int), names)
        return out[0], out[1], out[2], info, yt.astype(int)
    scale = {"rescale": 1.0 / 255}
    if name == "InceptionV3":
        scale = {"preprocessing_function": tf.keras.applications.inception_v3.preprocess_input}
    kw = dict(target_size=(r["size"], r["size"]), batch_size=r["batch"], class_mode="binary")
    tr = Gen(**scale, **r["aug"]).flow_from_directory(os.path.join(data, "train"), seed=seed, **kw)
    va = Gen(**scale).flow_from_directory(os.path.join(data, "val"), shuffle=False, **kw)
    te = Gen(**scale).flow_from_directory(os.path.join(data, "test"), shuffle=False, **kw)
    info = {p: (g.classes, [f.replace("\\", "/") for f in g.filenames]) for p, g in (("val", va), ("test", te))}
    return tr, va, te, info, tr.classes


def run(name, seed, data, out, folder, mobilenet_model=None, epochs=None, steps=None):
    import tensorflow as tf
    stem = os.path.join(out, "".join(c if c.isalnum() else "_" for c in name) + f"_seed{seed}")
    if os.path.exists(stem + ".csv"):
        return
    r = RECIPES[name]
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    tr, va, te, info, y = sources(name, r, data, seed)
    model = build(name, r, folder, mobilenet_model)
    C = tf.keras.callbacks
    calls = []
    if "factor" in r:
        calls.append(C.ReduceLROnPlateau(monitor="val_loss", factor=r["factor"], patience=3, min_lr=r.get("min_lr", 0)))
    if "stop" in r:
        calls.append(C.EarlyStopping(monitor=r["stop"][0], patience=r["stop"][1], restore_best_weights=True))
    best = stem + ".best.weights.h5"
    if name == "Xception":
        calls.append(C.ModelCheckpoint(best, monitor="val_accuracy", save_best_only=True, save_weights_only=True))
    cw = None
    if r.get("weighted"):
        cw = {c: len(y) / (2 * float((y == c).sum())) for c in (0, 1)}
    t0 = time.time()
    h = model.fit(tr, validation_data=va, epochs=epochs or r["epochs"], steps_per_epoch=steps, class_weight=cw,
                  callbacks=calls, verbose=0)
    if name == "Xception":
        model.load_weights(best)
        os.remove(best)
    rows = []
    for part, it in (("val", va), ("test", te)):
        p = model.predict(it, verbose=0).ravel()
        labels, names = info[part]
        rows += [(part, n, int(l), f"{q:.6f}") for n, l, q in zip(names, labels, p)]
    with open(stem + ".part", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["part", "image", "malignant", "probability"])
        w.writerows(rows)
    minutes = (time.time() - t0) / 60
    with open(stem + ".json", "w") as fh:
        json.dump({"network": name, "seed": seed, "epochs_run": len(h.history["loss"]), "minutes": round(minutes, 1),
                   "history": {k: [float(v) for v in vs] for k, vs in h.history.items()}}, fh)
    os.replace(stem + ".part", stem + ".csv")
    t = [(l, float(q) > 0.5) for part, _, l, q in rows if part == "test"]
    tp = sum(l and h_ for l, h_ in t)
    tn = sum((not l) and (not h_) for l, h_ in t)
    print(f"{name}, seed {seed}: {len(h.history['loss'])} epochs, {minutes:.0f} min, TP {tp} TN {tn}, "
          f"accuracy {100 * (tp + tn) / len(t):.2f}%", flush=True)


def main(data, out, seeds, folder="weights", mobilenet_model=""):
    """One process per run, so that memory is released between networks."""
    os.makedirs(out, exist_ok=True)
    for seed in seeds:
        for name in RECIPES:
            subprocess.run([sys.executable, os.path.abspath(__file__), "--one", name, str(seed), data, out, folder,
                            mobilenet_model], check=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"]:
        one, seed_, data_, out_, folder_, saved_ = sys.argv[2:8]
        run(one, int(seed_), data_, out_, folder_, saved_ or None)
    elif len(sys.argv) < 3:
        sys.exit(__doc__)
    else:
        main(sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]] or [1, 2, 3])
