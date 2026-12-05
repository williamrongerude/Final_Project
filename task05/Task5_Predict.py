import sys
import numpy as np
import joblib

saved = joblib.load("task05/model.joblib")
X = np.loadtxt("task05/task05_nooksack_flood/" + sys.argv[1], ndmin=2)

prob = saved["model"].predict_proba(X)[:, 1]
pred = (prob >= saved["threshold"]).astype(int)

np.savetxt(sys.argv[2], pred, fmt="%d")

from sklearn.metrics import f1_score
if sys.argv[1] == "dev.X":
    y_dev = np.loadtxt("task05/task05_nooksack_flood/dev.CT")
    print("Development F1:", f1_score(y_dev, pred))