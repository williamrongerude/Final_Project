import sys
import numpy as np
import joblib
from xgboost import XGBRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from Task2_Predict import preprocess, folder

X_train = np.loadtxt(folder + sys.argv[1], ndmin=2)
y_train = np.loadtxt(folder + sys.argv[2])
feature_names = open(folder + sys.argv[3]).read().splitlines()

X_train_weather = preprocess(X_train, feature_names)
today_train = X_train_weather["tmax_c_lag0"].fillna(X_train_weather["uil_tmax_c_lag0"]).to_numpy()
y_change = y_train - today_train

xgb = XGBRegressor(max_depth=4, learning_rate=0.03, n_estimators=500, reg_lambda=10, subsample=0.7, random_state=0)
hist = HistGradientBoostingRegressor(l2_regularization=1, max_iter=100, max_leaf_nodes=31, random_state=0)
ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=50))
ensemble = VotingRegressor([("xgb", xgb), ("hist", hist), ("ridge", ridge)])
svr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVR(C=10, gamma=0.005, epsilon=0.1))

ensemble.fit(X_train_weather, y_train)
svr.fit(X_train_weather, y_change)

joblib.dump({"ensemble": ensemble, "svr": svr, "feature_names": feature_names}, "task02/model.joblib", compress=3)