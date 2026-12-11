
import pandas as pd
from  sklearn.datasets import fetch_california_housing
from sklearn.model_selection  import train_test_split
import matplotlib.pyplot as plt

data=fetch_california_housing(as_frame=True)
df=data.frame
print(df.head())
print(df.isnull().sum())
X=df.drop(columns=["MedHouseVal"])
y=df["MedHouseVal"]

X_train,X_test,y_train,y_test=train_test_split(X,y, test_size=0.2, random_state=42) 

from sklearn.ensemble import RandomForestRegressor
model=RandomForestRegressor(n_estimators=100,random_state=42)
model.fit(X_train,y_train)

from sklearn.metrics import mean_absolute_error,r2_score
preds=model.predict(X_test)
print("averagr Error($100k):",mean_absolute_error)
print("R2 Score(0 or 1):",r2_score)
plt.scatter(y_test, preds , alpha=0.3)
plt.plot([0,5],[0,5],color="red",linestyle="--")
plt.title("Actual vs. Predicted House Prices ($100k)")
plt.xlabel("Actual Price($100k)")
plt.ylabel("Predicted Price ($100k)")
plt.show()
plt.savefig("chart.png")
