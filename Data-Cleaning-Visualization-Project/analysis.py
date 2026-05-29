import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("dataset/supermarket_sales.csv")

print(df.head())
print(df.info())

print(df.describe())

print(df.shape)
print(df.isnull().sum())

df.fillna(method="ffill", inplace=True)

df.drop_duplicates(inplace=True)

Q1 = df["Total"].quantile(0.25)

Q3 = df["Total"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR

upper = Q3 + 1.5 * IQR

df = df[
    (df["Total"] >= lower)
    &
    (df["Total"] <= upper)
]

df.to_csv(
    "dataset/cleaned_data.csv",
    index=False
)

plt.hist(df["Total"])

plt.title("Sales Distribution")

plt.show()

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True
)

plt.show()

plt.savefig(
    "images/sales_graph.png"
)