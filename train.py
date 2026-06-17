import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle
import os

df = pd.read_csv("data/laptops.csv")

X = df[['brand','ram','storage','processor_score']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

os.makedirs("model", exist_ok=True)

pickle.dump(model, open("model/model.pkl", "wb"))

print("Model trained successfully!")