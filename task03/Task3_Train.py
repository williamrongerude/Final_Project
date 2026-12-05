import sys
import numpy as np
import joblib
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from Task3_Predict import preprocess, remove_lag2

folder = "task03/task03_noaa_rain_tomorrow/"

X_train = np.loadtxt(folder + sys.argv[1], ndmin=2)
y_train = np.loadtxt(folder + sys.argv[2], dtype=int)
feature_names = open(folder + sys.argv[3]).read().splitlines()

X_train = preprocess(X_train, feature_names)
X_reduced = remove_lag2(X_train)

xgb = XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=100, reg_lambda=5, subsample=1.0, scale_pos_weight=4, random_state=0)
hist = HistGradientBoostingClassifier(class_weight="balanced", l2_regularization=0, max_iter=100, max_leaf_nodes=7, random_state=0)

logistic = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000))

xgb.fit(X_reduced, y_train)
hist.fit(X_train, y_train)
logistic.fit(X_reduced, y_train)

joblib.dump({"xgb": xgb, "hist": hist, "logistic": logistic, "feature_names": feature_names}, Path(__file__).with_name("model.joblib"), compress=3)