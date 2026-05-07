import streamlit as st
import matplotlib.pyplot as plt

from model import (
    get_stock_data,
    prepare_data,
    train_model,
    predict_future
)

st.title("📈 Stock Price Predictor")

ticker = st.text_input(
    "Enter Stock Ticker (Example: AAPL, TSLA, MSFT)",
    "AAPL"
)

if st.button("Predict"):

    data = get_stock_data(ticker)

    st.subheader("Stock Closing Prices")
    st.write(data.tail())

    X, y = prepare_data(data)

    model = train_model(X, y)

    predictions = predict_future(model, data)

    st.subheader("📊 Predicted Prices for Next 10 Days")

    for i, price in enumerate(predictions):
        st.write(f"Day {i+1}: ${price:.2f}")

    plt.figure(figsize=(12,6))
    plt.plot(data['Close'])

    plt.xlabel("Days")
    plt.ylabel("Closing Price")
    plt.title(f"{ticker} Stock Price")

    st.pyplot(plt)