import sys
import numpy as np
import pandas as pd
import joblib

folder = "task02/task02_noaa_next_day_high/"

def annual_features(df):
  df = df.copy()
  day = df["day_of_year"]
  angle = 2 * np.pi * day / 365.2425

  df["year_sin"] = np.sin(angle)
  df["year_cos"] = np.cos(angle)

  return df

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
  # Temperature change since yesterday
  df["temp_change"] = df["tmax_c_lag0"] - df["tmax_c_lag1"]
  df["uil_temp_change"] = df["uil_tmax_c_lag0"] - df["uil_tmax_c_lag1"]

  # Temperature difference between stations
  df["station_temp_diff"] = df["tmax_c_lag0"] - df["uil_tmax_c_lag0"]

  # Atmospheric pressure difference
  df["pressure_change"] = df["uil_slp_hpa_lag0"] - df["uil_slp_hpa_lag1"]

  # Temperature and dew point difference
  df["dewpoint_diff"] = df["uil_tmax_c_lag0"] - df["uil_dewpt_c_lag0"]

  # Temperature and annual periodicity interactions
  for col in ["tmax_c_lag0", "tmin_c_lag0", "uil_tmax_c_lag0", "uil_tmin_c_lag0"]:
    df[col + "_sin"] = df[col] * df["year_sin"]
    df[col + "_cos"] = df[col] * df["year_cos"]

    # Temperature trend over two days
  df["uil_temp_trend"] = df["uil_tmax_c_lag0"] - df["uil_tmax_c_lag2"]

  # Change in overnight temperatures
  df["min_temp_change"] = df["tmin_c_lag0"] - df["tmin_c_lag1"]
  df["uil_min_temp_change"] = df["uil_tmin_c_lag0"] - df["uil_tmin_c_lag1"]

  # Changes in atmospheric moisture
  df["dewpoint_change"] = df["uil_dewpt_c_lag0"] - df["uil_dewpt_c_lag1"]

  # Total precipitation over three days
  df["prcp_total"] = df["prcp_mm_lag0"] + df["prcp_mm_lag1"] + df["prcp_mm_lag2"]
  df["uil_prcp_total"] = df["uil_prcp_mm_lag0"] + df["uil_prcp_mm_lag1"] + df["uil_prcp_mm_lag2"]

  # Interaction between wind and temperature differences
  df["wind_temp_x"] = df["uil_wsf2_ms_lag0_x"] * df["station_temp_diff"]

  return df

def preprocess(X, feature_names):
    df = pd.DataFrame(X, columns=feature_names)
    df = annual_features(df)
    df = wind_features(df, replace=True)
    return weather_features(df)

if __name__ == "__main__":
    saved = joblib.load("task02/model.joblib")
    X = np.loadtxt(folder + sys.argv[1], ndmin=2)
    X = preprocess(X, saved["feature_names"])
    today = X["tmax_c_lag0"].fillna(X["uil_tmax_c_lag0"]).to_numpy()
    pred = 0.6 * saved["ensemble"].predict(X) + 0.4 * (saved["svr"].predict(X) + today)
    np.savetxt(sys.argv[2], pred)
    
    from sklearn.metrics import mean_squared_error
    if sys.argv[1] == "dev.X":
        y_dev = np.loadtxt("task02/task02_noaa_next_day_high/dev.RT")
        print("Development MSE:", mean_squared_error(y_dev, pred))

