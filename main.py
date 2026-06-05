import pandas as pd
import numpy as np
from pandas.core import groupby


df = pd.read_csv('train.csv')
df1 = df.groupby('Survived')['Fare'].mean()
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Family_size'] = df['SibSp'] + df['Parch'] + 1
def status_check(dataframe):
    if dataframe['Age'] >= 18:
        return 'Adult'
    else:
        return 'Child'

def vzyat_title(row):
    title_chk = row['Name'].split(',')
    kek = title_chk[1]
    kek = kek.split('.')
    return kek[0].strip()
def check_family_size(dataframe):
    if dataframe['Family_size'] == 1:
        return 'Alone'
    elif dataframe['Family_size'] <= 4: 
        return 'Small'
    else:
        return 'Large'
df['Title'] = df.apply(vzyat_title, axis=1)
df['Family_size'] = df.apply(check_family_size, axis=1)
df['status'] = df.apply(status_check, axis=1)
print(df.head(10).to_string())
print(df1.head(10).to_string())

