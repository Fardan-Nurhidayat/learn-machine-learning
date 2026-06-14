import numpy as np
import seaborn
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

try :
    housing = fetch_california_housing(as_frame=True)
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit(1)

df = housing.frame

X = df.drop(columns=['MedHouseVal'])
y = df['MedHouseVal']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

train_df = X_train.copy()
train_df['MedHouseVal'] = y_train

print(train_df.describe(include='all'))
# print(train_df.shape)

plt.figure(figsize=(10, 6))
seaborn.heatmap(train_df.corr(), annot=True , cmap='coolwarm')
# seaborn.scatterplot(
#     data=train_df,
#     x="MedInc",
#     y="MedHouseVal"
# )
plt.show()