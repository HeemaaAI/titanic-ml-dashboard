import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("train.csv")

df["Age"].fillna(df["Age"].median(), inplace=True)

df["Sex"] = df["Sex"].map({"male":0,"female":1})

df = df[["Pclass","Sex","Age","Fare","Survived"]]

X = df.drop("Survived", axis=1)
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
X,y,test_size=0.2,random_state=42)

model = RandomForestClassifier()

model.fit(X_train,y_train)

import os
import pickle

os.makedirs("models", exist_ok=True)

pickle.dump(model, open("models/model.pkl", "wb"))

