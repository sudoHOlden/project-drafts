import pandas as pd
import numpy as np


def calculate_mse(true, pred):
    #переводим наши списки в масивы что бы все быстрее считалось
    true = np.array(true)
    pred = np.array(pred)
    #дальше как я понял вычетаем разницу
    res = true - pred
    #потом возводим в квадрат и делим на кол-во элементов что бы получить среднее значение
    return np.mean(np.square(res))
def calculate_mse_gradient(true, pred):
    # переводим наши списки в масивы что бы все быстрее считалось
    true = np.array(true)
    pred = np.array(pred)
    #тут не помню почему так и зачем это ровно так же как и впервом просто могу сказать что вычетам разницу
    res = pred - true
    #считаем среднее арефметичиское
    return 2 / len(true) * res

learning_rate = 0.1

df = pd.read_csv("train.csv")
y_true = np.array(df['Survived'].head(5))
y_pred = np.array(df['Pclass'].head(5))

for i in range(20+1):
    grad = calculate_mse_gradient(y_true, y_pred)
    y_pred = y_pred - (learning_rate * grad)
    error = calculate_mse(y_true, y_pred)
    print(f"Шаг {i}, Ошибка: {error} ")
print(y_true)

