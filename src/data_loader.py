import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
def load_data_preprocessing(file_path):
    data=pd.read_csv(file_path)
    # Features with zero , Replace with Nan
    columns=['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI']
    data[columns]=data[columns].replace(0,np.nan)
    x=data.drop('Outcome',axis=1)
    y=data.Outcome
    return x , y
def get_train_test_data(x , y , test_size=0.3 , random_state=42):
    x_train , x_test , y_train , y_test = train_test_split(x , y , test_size=test_size , random_state=random_state ,stratify=y)
    skewed_features=['Pregnancies','Insulin','SkinThickness','DiabetesPedigreeFunction','Age']
    other_features=[col for col in x.columns if col not in skewed_features]
    return x_train , x_test , y_train , y_test , skewed_features , other_features