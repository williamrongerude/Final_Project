# Final_Project

How to use task 2

(From root of repo)

Run dependencies:
pip install numpy pandas joblib scikit-learn==1.7.2 xgboost==3.2.0

Place noaa next high data into task02 folder

Train:
python3 task02/Task2_Train.py train.X train.RT feature_names.txt

Predict:
(Replace dev.X with test.X for testing)
python3 task02/Task2_Predict.py dev.X predictions.RT

How to use task 3

(From root of repo)

Run dependencies:
pip install numpy pandas joblib scikit-learn==1.7.2 xgboost==3.2.0

Place noaa rain tomorrow data into task03 folder

Train:
python3 task03/Task3_Train.py train.X train.CT feature_names.txt

Predict:
(Replace dev.X with test.X for testing)
python3 task03/Task3_Predict.py dev.X predictions.CT

How to use task 5

(From root of repo)

Run dependencies:
pip install numpy pandas joblib scikit-learn==1.7.2 xgboost==3.2.0

Place nooksack data into task05 folder

Train:
python3 task05/Task5_Train.py train.X train.CT feature_names.txt

Predict:
(Replace dev.X with test.X for testing)
python3 task05/Task5_Predict.py dev.X predictions.CT
