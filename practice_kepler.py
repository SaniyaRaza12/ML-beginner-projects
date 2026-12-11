
import pandas as pd
import matplotlib.pyplot as plt
df=pd.read_csv("cumulative.csv")
print(len(df))
print(df.shape)
print(df.isnull().sum())
earth_sized=df[(df["koi_disposition"]=="CONFIRMED") & (df["koi_prad"] <= 1.5)]
print("earth sized confirmed planets:", len(earth_sized))
df=df[df["koi_prad"] <= 1.5]
print(len(df))
print(df.groupby("koi_disposition")[["koi_prad","koi_teq"]].mean())
#plt.scatter(df["koi_period"],df["koi_teq"])
#plt.show()
df["large_planets"]=df["koi_prad"]>4.0
print(df["large_planets"].value_counts())
zoomed=df[df["koi_period"]<100]
print(plt.scatter(
  zoomed["koi_period"] , zoomed["koi_teq"] , alpha=0.5))
plt.show()
plt.title("Orbital Period (< 100 days) vs Temperature")
plt.xlabel("Orbital Period (days)")
plt.ylabel("Temperature (K)")
plt.savefig("chart.png")