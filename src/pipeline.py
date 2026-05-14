import pandas as pd 
import numpy as np 
from sklearn.base import BaseEstimator , TransformerMixin
from sklearn.pipeline import Pipeline 
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler , FunctionTransformer 

class OutlierCapper(BaseEstimator , TransformerMixin):
    def __init__(self , factor=3): # For Z= +-3 
        self.factor=factor
        self.upper=None
        self.lower=None
    def fit( self , x ,y = None):
        df=pd.DataFrame(x)
        self.upper = df.mean() + self.factor * df.std()    
        self.lower = df.mean() - self.factor * df.std()   
        return self
    def transform(self ,x):
        df=pd.DataFrame(x)
        return df.clip(lower=self.lower , upper=self.upper , axis=1)
    def get_feature_names_out(self ,input_features=None ):
        return input_features

class FeatureEngineeringDiabetes(BaseEstimator , TransformerMixin):
    def fit( self ,x ,y=None) :
        return self
    def transform(self , x):
        df=pd.DataFrame(x)
        df["Glucose_BMI"]=df["Glucose"]*df["BMI"]
        df=df.drop(['Glucose','BMI'] ,axis=1) 
        return df
    def get_feature_names_out(self ,input_features=None):
        features_names=[f for f in input_features if f not in ["Glucose","BMI"]]
        features_names.append('Glucose_BMI')
        return np.array(features_names)
    
    
def log_transform(x):
    return np.log1p(x) 

def get_preprocessing_pipeline(skewed_features , other_features):
    processor=ColumnTransformer([
        ('Log',FunctionTransformer(log_transform,feature_names_out='one-to-one'),skewed_features),
        ('Pass','passthrough',other_features)
    ],
        remainder='drop',
        verbose_feature_names_out=False
    )
    full_pipeline=Pipeline([
        ('Imputer',SimpleImputer(strategy='median')),
        ('log_transform',processor),
        ('feature_eng',FeatureEngineeringDiabetes()),
        ('Capper',OutlierCapper()),
        ("Standarized",StandardScaler())
    ])
    full_pipeline.set_output(transform='pandas')
    return full_pipeline
 