import sys
import numpy as np
import joblib

saved = joblib.load("task05/model.joblib")
X = np.loadtxt(sys.argv[1], ndmin=2)

prob = saved["model"].predict_proba(X)[:, 1]
pred = (prob >= saved["threshold"]).astype(int)

np.savetxt(sys.argv[2], pred, fmt="%d")