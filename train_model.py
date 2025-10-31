import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_curve, auc, accuracy_score
import joblib


df = pd.read_csv("heart_disease_uci (1).csv")


df = df.drop(columns=["id","dataset","ca","thal","slope"])
df = df.dropna(subset=["fbs","exang","restecg","trestbps","chol","oldpeak"])
df = pd.get_dummies(df,columns=["sex","fbs","exang"],drop_first=True,dtype=int)
df[["thalch", "chol", "trestbps","oldpeak"]] = df[["thalch", "chol", "trestbps","oldpeak"]].astype(int)

le=LabelEncoder()
df["cp"]= le.fit_transform(df["cp"])

le2=LabelEncoder()
df["restecg"]= le2.fit_transform(df["restecg"])



x = df.drop(columns=["num"])
y = df["num"].apply(lambda i: 0 if i==0 else 1)



x_train,x_test,y_train,y_test=train_test_split(x,y,train_size=0.8,random_state=42)
model = RandomForestClassifier()
model.fit(x_train, y_train)



y_prob = model.predict_proba(x_test)[:,1]
    # ROC optimizasyonu gibi işlemler
fpr, tpr, threshold = roc_curve(y_test, y_prob)
optimal_idx = np.argmax(tpr - fpr)
optimal_threshold = threshold[optimal_idx]
y_pred = (y_prob >= optimal_threshold).astype(int)

joblib.dump(optimal_threshold, "optimal_threshold.pkl")


joblib.dump(model, "heart_model.pkl")


score=model.score(x_test,y_test)
scores=cross_val_score(model,x,y,cv=5)
cross_val=scores.mean()
print("score=",score*100,"/////","cross_val_score=",cross_val*100)