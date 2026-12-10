import pandas as pd 
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,classification_report,roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier


df = pd.read_csv("Customer-Churn.csv")
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'],errors = "coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

df["ChargeRatio"] = df["MonthlyCharges"] / ((df["TotalCharges"])/(df["tenure"]+1)+1e-5)
addon_cols = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

df["Totaladdons"] = (df[addon_cols] == "Yes").sum(axis = 1)
X = pd.get_dummies(df.drop("Churn",axis = 1))
y = df['Churn']


X_train,X_test,y_train,y_test = train_test_split(X,y, test_size=0.2, random_state=42)

model = HistGradientBoostingClassifier( max_iter=200,
    learning_rate=0.05,
    max_depth=4,  # Restricting depth stops the model from memorizing noise
    l2_regularization=1.0,random_state=42)

model.fit(X_train,y_train)

predictions = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]
print(f"Accuracy Score: {accuracy_score(y_test,predictions):.2%}")
print(f"ROC-AUCScore: {roc_auc_score(y_test, probs):.4f}")
print("\nDetailed Report:\n", classification_report(y_test, predictions))