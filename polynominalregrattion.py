
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split

st.title("Polynomial Regression - Prediction")

st.header("Step 1: Load and display data")

uploaded_file = st.file_uploader("Upload CSV file", type="csv")

if uploaded_file is None:
    st.info("Upload a CSV file with X and Y columns to continue.")
    st.stop()

data = pd.read_csv(uploaded_file)

required_columns = {"X", "Y"}
missing_columns = required_columns.difference(data.columns)

if missing_columns:
    st.error(f"CSV is missing required columns: {', '.join(sorted(missing_columns))}")
    st.stop()

st.dataframe(data)

st.header("Step 2: Visualize data")

fig, ax = plt.subplots()
ax.scatter(data["X"], data["Y"], color="blue")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_title("Polynomial Data Plot")
st.pyplot(fig)

st.header("Step 3: Convert data into polynomial features")

x = data[["X"]]
y = data["Y"]

poly = PolynomialFeatures(degree=2)
x_poly = poly.fit_transform(x)

st.write("Polynomial features created successfully")

st.header("Step 4: Split the data")

x_train, x_test, y_train, y_test = train_test_split(
    x_poly, y, test_size=0.2, random_state=42
)

st.write("Training and testing data split successfully")

st.header("Step 5: Train Polynomial Regression Model")

regressor = LinearRegression()
regressor.fit(x_train, y_train)

st.success("Polynomial Regression Model trained successfully")

st.header("Step 6: Visualize predicted curve")

fig2, ax2 = plt.subplots()

ax2.scatter(x["X"], y, color="blue", label="Actual data")

x_curve = pd.DataFrame({
    "X": sorted(x["X"])
})

x_curve_poly = poly.transform(x_curve)

ax2.plot(
    x_curve["X"],
    regressor.predict(x_curve_poly),
    color="red",
    label="Predicted curve"
)

ax2.set_xlabel("X")
ax2.set_ylabel("Y")
ax2.set_title("Polynomial Regression Curve")
ax2.legend()

st.pyplot(fig2)

st.header("Step 7: Predict new value")

new_x = st.number_input(
    "Enter X value",
    min_value=-10.0,
    max_value=10.0,
    step=0.5
)

if st.button("Predict"):
    prediction_input = pd.DataFrame({"X": [new_x]})
    prediction_poly = poly.transform(prediction_input)

    predicted_y = regressor.predict(prediction_poly)

    st.success(
        f"Predicted Y value for X = {new_x} is: {predicted_y[0]:.2f}"
    )
