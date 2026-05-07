import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

def get_stock_data(ticker, period="2y"):

    data = yf.download(ticker, period=period)

    data = data[['Close']]

    data.dropna(inplace=True)

    return data

def prepare_data(data):

    data['Prediction'] = data['Close'].shift(-10)

    X = np.array(data.drop(['Prediction'], axis=1))[:-10]

    y = np.array(data['Prediction'])[:-10]

    return X, y

def train_model(X, y):

    x_train, x_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2
    )

    model = LinearRegression()

    model.fit(x_train, y_train)

    return model

def predict_future(model, data):

    last_days = data.tail(10)

    X_future = np.array(last_days)

    predictions = model.predict(X_future)

    return predictions