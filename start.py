from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

# data = {
#     'player': ['Guts', 'Griffith', 'Casca', 'Zodd', 'Puck', 'Guts', 'Griffith', 'Casca'],
#     'mission': ['Assault', 'Stealth', 'Assault', 'Assault', 'Stealth', 'Stealth', 'Assault', 'Stealth'],
#     'kills': [15, 8, 6, 20, 1, 12, 10, 4],
#     'survived': [True, True, False, False, True, True, True, False]
# }
#
# df = pd.DataFrame(data)
# # я решил сначала всех сгрупировать что бы было удобнее работать с данными
# df = df.groupby('player')['kills'].sum().reset_index()
# print(df.sort_values(by='kills', ascending=False))
# print("top killer player",df['kills'].max())
# print(df.loc[df.idxmax()['kills']])


# players = pd.DataFrame({
#     'player': ['Guts', 'Griffith', 'Casca', 'Zodd'],
#     'faction': ['Black Swordsman', 'Band of the Hawk', 'Band of the Hawk', 'Apostle']
# })
#
# stats = pd.DataFrame({
#     'name': ['Guts', 'Griffith', 'Casca', 'Puck'],
#     'kills': [27, 18, 10, 1]
# })
#
# df = pd.merge(players, stats,how = 'left',left_on='player',right_on='name')
# print(df)
#      player           faction      name  kills
# 0      Guts   Black Swordsman      Guts   27.0
# 1  Griffith  Band of the Hawk  Griffith   18.0
# 2     Casca  Band of the Hawk     Casca   10.0
# 3      Zodd           Apostle       NaN    NaN


# cars = pd.DataFrame({
#     'brand': ['BMW', 'Audi', 'BMW', 'Mercedes', 'Audi', 'BMW'],
#     'year': [2015, 2018, 2020, 2016, 2019, 2017],
#     'price': [15000, 22000, 35000, 28000, 19000, 18000],
#     'mileage': [120000, 80000, 30000, 95000, 60000, 110000]
# })
#
# df = cars.groupby('brand')[['mileage','price']].mean().reset_index()
# print(df.round(1))



df = pd.read_csv("car data.csv")
df["Price_Diff"] = df["Present_Price"] - df["Selling_Price"]
lol = df["Driven_kms"] >= 200000
df = df[df["Driven_kms"] <= 200000]
df['Car_age'] = 2026 - df['Year']
# print(df.describe().to_string())
# print(len(df))
# df['Selling_Price'].plot(kind='hist')
# plt.show()
fuel = df.groupby('Fuel_Type')['Selling_Price'].mean().reset_index()
df = pd.get_dummies(df, columns=['Fuel_Type','Selling_type','Transmission'], dtype=int)
df = df.drop(['Car_Name'], axis=1)
y = df['Selling_Price']
X = df.drop(columns=['Selling_Price', 'Present_Price'])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
# plt.scatter(x=y_test, y=y_pred, color='red')
# plt.plot([0, 25], [0, 25], color='blue')
# plt.show()
print(mean_absolute_error(y_test, y_pred))
print(r2_score(y_test, y_pred))
print(X_train.shape)
print(y_train.shape)
print('-'*50)
features = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
})
print(features.sort_values(by='importance', ascending=False))
print(model.feature_importances_)
print(df.head(10).to_string())
# df.plot(kind='scatter', x='Selling_Price', y='Driven_kms')
# plt.show()