
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
url="https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df=pd.read_csv(url)
df.columns=df.columns.str.lower()
print(df.columns)
print(df.isnull().sum())   #print 

# clean missing values & drop unneeded text columns
df=df.drop(
  columns=["name","ticket","cabin","passengerid"], errors="ignore"
  )
df['age']=df['age'].fillna(df['age'].median())
df= df.dropna()
print(df.isnull().sum())   

#Convert text categories ("sex", "embarked") into numeric values
df=pd.get_dummies(df, columns=["sex","embarked"], drop_first=True)

#step 4: Split and train Random Forest Classifier
X=df.drop(columns=["survived"])
Y=df["survived"]

X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

model=RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

preds=model.predict(X_test)
print(classification_report(y_test, preds))

importances=pd.Series(model.feature_importances_, index=X.columns)
importances.sort_values().plot(kind="barh", title="Feature Importances")
plt.title("what mattered most for titanic survival?")
plt.xlabel("importance")
plt.tight_layout()
plt.show()
plt.savefig("chart.png")