import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv("energydata_complete.csv")
df.head()
df.shape
df.dtypes
df.isnull().sum()

df['date'] = pd.to_datetime(df['date'])

df['hour'] = df['date'].dt.hour
df['day'] = df['date'].dt.day
df['month'] = df['date'].dt.month
#Normalization
scaler = StandardScaler()

num_cols = df.select_dtypes(include=np.number).columns
df[num_cols] = scaler.fit_transform(df[num_cols])

#PART B: Exploratory Data Analysis
mean = df['Appliances'].mean()
median = df['Appliances'].median()
var = df['Appliances'].var()
std = df['Appliances'].std()
#Histogram
sns.histplot(df['Appliances'], bins=30, kde=True)
plt.savefig('histogram.png')
plt.close()
sns.scatterplot(x='T1', y='Appliances', data=df)
plt.savefig('scatter.png')
plt.close()                                          #scatter plots
#Correlation matrix
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), cmap='coolwarm')
plt.savefig('heatmap.png')
plt.close()
print(df.corr()['Appliances'].sort_values(ascending=False))     #Strong correlation
sns.boxplot(df['Appliances'])
plt.savefig('boxplot.png')
plt.close()                                              #Outliers

#Part C: Feature Engineering
df['temp_avg'] = (df['T1'] + df['T2']) / 2
df['humidity_avg'] = (df['RH_1'] + df['RH_2']) / 2
df['temp_humidity_interaction'] = df['T1'] * df['RH_1']
df['Appliances_log'] = np.log1p(df['Appliances'])

#Part D: Regression Modeling
#Train-test split
X = df.drop(['Appliances', 'date'], axis=1)
y = df['Appliances']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
#Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)
#Decision Tree
dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)
#Compare predictions
plt.scatter(y_test, y_pred_lr)
plt.title("Linear Regression")
plt.savefig('linear_regression_pred.png')
plt.close()

plt.scatter(y_test, y_pred_dt)
plt.title("Decision Tree")
plt.savefig('decision_tree_pred.png')
plt.close()

#Part E: Evaluation & Error Analysis
#Metrics
def evaluate(y_true, y_pred):
    print("RMSE:", np.sqrt(mean_squared_error(y_true, y_pred)))
    print("MAE:", mean_absolute_error(y_true, y_pred))
    print("R2:", r2_score(y_true, y_pred))
print("Linear Regression")
evaluate(y_test, y_pred_lr)

print("Decision Tree")
evaluate(y_test, y_pred_dt)
#Residual plots
residuals = y_test - y_pred_lr
sns.histplot(residuals)
plt.title("Residuals LR")
plt.savefig('residuals.png')
plt.close()
#Cross-validation
scores = cross_val_score(lr, X, y, cv=5, scoring='r2')
print("Cross-validation scores mean:", scores.mean(), "std:", scores.std())

#Part F: Presentation & Reflection
print(pd.Series(lr.coef_, index=X.columns).sort_values())