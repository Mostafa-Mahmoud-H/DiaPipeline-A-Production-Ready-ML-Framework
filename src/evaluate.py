from data_loader import load_data_preprocessing , get_train_test_data
import os
import joblib
from sklearn.metrics import classification_report , confusion_matrix ,accuracy_score
import matplotlib.pyplot as plt 
import seaborn as sns

def evaluation():
    raw_data_path=r"D:\ALL WORK FLOW\Machine_Learning\Some_Regression_Models\Logistic_Regression\LogisticRegressionProjects\DiabetesProject\Diabetes_Prediction_Project\data\raw\diabetes.csv"
    model_path=r"D:\ALL WORK FLOW\Machine_Learning\Some_Regression_Models\Logistic_Regression\LogisticRegressionProjects\DiabetesProject\Diabetes_Prediction_Project\models\LogisticReggModel.pkl"
    
    x , y =load_data_preprocessing(raw_data_path)
    _,x_test,_,y_test,_,_=get_train_test_data(x,y)
    
    # Loading Model
    if not os.path.exists(model_path):
        print(f"Not exist in {model_path}")
        return
    model=joblib.load(model_path)
    y_predict= model.predict(x_test)
    
    # Model Class Report:
    print("Classification Report")
    print(classification_report(y_test,y_predict))
    print(f"Accuracy : {accuracy_score(y_test, y_predict)}")
    print("Confusion Matrix ")
    print(confusion_matrix(y_test , y_predict))
    
    cm=confusion_matrix(y_test , y_predict) 
    plt.figure(figsize=(8,6))
    sns.heatmap(cm ,annot=True ,cmap='Blues' ,fmt='d' , xticklabels=['Non-Diabetic', 'Diabetic'] , yticklabels=['Non-Diabetic', 'Diabetic'])    
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix - Diabetes Prediction')
    
    os.makedirs("Reports" ,exist_ok=True)
    plt.savefig("Reports\ConfusionMatrix.png")
    print("Saved")
    plt.show()
    return evaluation
 
if __name__=="__main__":
     evaluation()