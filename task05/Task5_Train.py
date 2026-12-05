import sys
import numpy as np
import joblib
from xgboost import XGBClassifier

folder = "task05/task05_nooksack_flood/"
X_train = np.loadtxt(folder + sys.argv[1], ndmin=2)
y_train = np.loadtxt(folder + sys.argv[2], dtype=int)
feature_names = open(folder + sys.argv[3]).read().splitlines()

constraints = ["qmax_cfs_lag0"] + [f"prcp_mm_lag{i}" for i in range (7)]

monotone = tuple(1 if feature in constraints else 0 for feature in feature_names)

model = XGBClassifier(max_depth=2, learning_rate=0.1, n_estimators=200, reg_lambda=10, min_child_weight=3, subsample=0.7, scale_pos_weight=1, 
                      monotone_constraints=monotone, random_state=0)

model.fit(X_train, y_train)

joblib.dump({"model": model, "threshold": 0.275, "feature_names": feature_names
}, "task05/model.joblib", compress=3)