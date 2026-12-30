# Worst-case paired testing of classifiers from confusion matrices

Code and data for the article "Which Skin Lesion Classifier Is Better? Worst-Case Paired Testing of Deep Networks from Published Results".

- `paired_bounds.py`: smallest and largest exact McNemar p-value for two confusion matrices; reproduces the results for the ten published networks.
- `conservatism_check.py`: comparison of the limits with the actual test on two public data sets (Sec. 3.4).
- `repeat_training.py`: trains the seven networks with three random seeds and saves the prediction for every image (Sec. 2.6).
- `repeat_predictions.csv`: predicted probability of malignancy from all 21 runs for the 660 test images (`part` = test) and the 527 validation images (`part` = val).
- `analyze_repeats.py`: reproduces the results of the 21 runs. Usage: `python analyze_repeats.py repeat_predictions.csv shared_lesions.csv`
- `shared_lesions.py`: finds test images whose lesion also appears in the training folder (Sec. 3.7).
- `shared_lesions.csv`: the 116 test images confirmed by inspection, with the closest matching image.

The images are at https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign. The distributed training folder was divided into `train` and `val`; the validation images are those listed with `part` = val in `repeat_predictions.csv`. Move them from `train` to `val` before running `repeat_training.py` or `shared_lesions.py`.

Requirements: Python 3.10 or later, numpy, scipy, scikit-learn, opencv-python, and, for training only, TensorFlow 2.22.
