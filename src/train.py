import os
from data_loader import load_data_preprocessing , get_train_test_data
from pipeline import get_preprocessing_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from pipeline import Pipeline
import joblib

def train_model():
    raw_data_path=r"D:\ALL WORK FLOW\Machine_Learning\Some_Regression_Models\Logistic_Regression\LogisticRegressionProjects\DiabetesProject\Diabetes_Prediction_Project\data\raw\diabetes.csv"
    model_path=r"D:\ALL WORK FLOW\Machine_Learning\Some_Regression_Models\Logistic_Regression\LogisticRegressionProjects\DiabetesProject\Diabetes_Prediction_Project\models\LogisticReggModel.pkl"
    os.makedirs('models',exist_ok=True)
    print("Training Start")
    x , y =load_data_preprocessing(raw_data_path)
    x_train , x_test , y_train , y_test , skewed_features , other_features =get_train_test_data(x ,y ,test_size=0.3 , random_state= 42)
    print(f'Data Loaded and split. Training Data Size : {len(x_train )}, { len(x_test)} ')
    
    preprocessing_pipeline=get_preprocessing_pipeline(skewed_features , other_features)
    
    # full_model=Pipeline([
    #     ('Preprocessing',preprocessing_pipeline),
    #     ('model',LogisticRegression(class_weight='balanced'))
    # ])
    # print("-----Traninig The Model-----.")
    # full_model.fit(x_train,y_train)
    
    # Using Hyperparameters Tuning: Using GridSearch :
    param_grid=[
        {
            'C':[0.001,0.01,0.1,1,10,100],
            'penalty':['l2'],
            'solver': ['lbfgs', 'liblinear']
        },
        {
            'C':[0.001,0.01,0.1,1,10,100],
            'penalty':['l1'],
            'solver':['liblinear']
        }
    ]
    Logistic_Reg=LogisticRegression(max_iter=1000)
    grid_search=GridSearchCV(estimator=Logistic_Reg,param_grid=param_grid,scoring='accuracy' ,cv=5 ,verbose=1)
    print("--- 🔎 Searching for the best parameters... ---") 
    X_train_processed = preprocessing_pipeline.fit_transform(x_train) 
    grid_search.fit(X_train_processed, y_train)
    best_model = grid_search.best_estimator_
    print(f"✅ Best Parameters found: {grid_search.best_params_}")
    print(f"📈 Best Cross-validation Accuracy: {grid_search.best_score_:.2f}")
    
    
    full_model = Pipeline([
        ('preprocessor', preprocessing_pipeline),
        ('classifier', grid_search.best_estimator_)
    ])
    
    joblib.dump(full_model , model_path)
    print(f"Model Save Successfuly at : {model_path}")
if __name__ == '__main__':
    train_model()    
    
    
    
    
    
    