import sys
import numpy as np
import pandas as pd
import joblib

wind_pairs = [("wsf2_ms_lag0", "wdf2_deg_lag0"), ("wsf5_ms_lag0", "wdf5_deg_lag0"),
              ("wsf2_ms_lag1", "wdf2_deg_lag1"), ("wsf5_ms_lag1", "wdf5_deg_lag1"),
              ("wsf2_ms_lag2", "wdf2_deg_lag2"), ("wsf5_ms_lag2", "wdf5_deg_lag2"),
              ("uil_wsf2_ms_lag0", "uil_wdf2_deg_lag0"), ("uil_wsf2_ms_lag1", "uil_wdf2_deg_lag1"),
              ("uil_wsf2_ms_lag2", "uil_wdf2_deg_lag2")]

def wind_features(df, replace=False):
    df = df.copy()

    for speed, direction in wind_pairs:
        wind_speed = df[speed]
        wind_angle = df[direction] * np.pi / 180

        df[speed + "_x"] = wind_speed * np.cos(wind_angle)
        df[speed + "_y"] = wind_speed * np.sin(wind_angle)

        if replace:
            df = df.drop(columns=[speed, direction])

    return df

def weather_features(df):
    df = df.copy()

    df["uil_prcp_total"] = df["uil_prcp_mm_lag0"] + df["uil_prcp_mm_lag1"] + df["uil_prcp_mm_lag2"]
    df["uil_prcp_change"] = df["uil_prcp_mm_lag0"] - df["uil_prcp_mm_lag1"]
    df["pressure_change"] = df["uil_slp_hpa_lag0"] - df["uil_slp_hpa_lag1"]
    df["dewpoint_diff"] = df["uil_tmax_c_lag0"] - df["uil_dewpt_c_lag0"]
    df["wind_prcp_x"] = df["uil_wsf2_ms_lag0_x"] * df["uil_prcp_mm_lag0"]
    df["wind_prcp_y"] = df["uil_wsf2_ms_lag0_y"] * df["uil_prcp_mm_lag0"]

    return df

def annual_features(df):
    df = df.copy()
    day = df["day_of_year"]
    angle = 2 * np.pi * day / 365.2425

    df["year_sin"] = np.sin(angle)
    df["year_cos"] = np.cos(angle)

    return df

def remove_lag2(df):
    return df.drop(columns=[col for col in df.columns if "_lag2" in col])

def preprocess(X, feature_names):
    df = pd.DataFrame(X, columns=feature_names)
    df = wind_features(df, replace=True)
    df = weather_features(df)
    df = annual_features(df).drop(columns="day_of_year")
    return df

if __name__ == "__main__":
    saved = joblib.load("task03/model.joblib")
    X = np.loadtxt("task03/task03_noaa_rain_tomorrow/" + sys.argv[1], ndmin=2)

    X = preprocess(X, saved["feature_names"])
    X_reduced = remove_lag2(X)

    prob = np.average([
        saved["xgb"].predict_proba(X_reduced),
        saved["hist"].predict_proba(X),
        saved["logistic"].predict_proba(X_reduced)
    ], weights=[2, 1, 2], axis=0)

    pred = np.argmax(prob, axis=1)
    np.savetxt(sys.argv[2], pred, fmt="%d")

    from sklearn.metrics import f1_score
    if sys.argv[1] == "dev.X":
        y_dev = np.loadtxt("task03/task03_noaa_rain_tomorrow/dev.CT")
        print("Development F1:", f1_score(y_dev, pred))