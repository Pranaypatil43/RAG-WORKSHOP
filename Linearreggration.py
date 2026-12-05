import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

st.title("simple linearreggration - Salary Predection")
st.header("step1: Load and display data")
uploaded_file = st.file_uploader("upload csv file", type="csv")

if uploaded_file is None:
    st.info("Upload a CSV file with YearsExperience and Salary columns to continue.")
    st.stop()

data = pd.read_csv(uploaded_file)
required_columns = {"YearsExperience", "Salary"}
missing_columns = required_columns.difference(data.columns)
if missing_columns:
    st.error(f"CSV is missing required columns: {', '.join(sorted(missing_columns))}")
    st.stop()

st.dataframe(data)

st.header("step 2 : visualize salary vs Expreience")
fig, ax = plt.subplots()
ax.scatter(data["YearsExperience"], data["Salary"], color="blue")
ax.set_xlabel("Year of experience")
ax.set_ylabel("salary")
ax.set_title("salary plot")
st.pyplot(fig)

st.header("Step 3 : train Liner reggration model")
x = data[["YearsExperience"]]
y = data["Salary"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

regressor = LinearRegression()
regressor.fit(x_train, y_train)
st.success("Model train sucessfully")

st.header("Step 6 : predict salary")
fig2, ax2 = plt.subplots()
ax2.scatter(x_train["YearsExperience"], y_train, color="blue", label="actual data")
ax2.plot(
    x_train["YearsExperience"],
    regressor.predict(x_train),
    color="red",
    label="predicted line",
)
ax2.set_xlabel("year of experience")
ax2.set_ylabel("salary")
ax2.legend()
st.pyplot(fig2)

st.header("Step 7 : predict salary for new data")
new_experience = st.number_input("enter year of experience", min_value=0.0, max_value=50.0, step=0.5)
if st.button("predict salary"):
    prediction_input = pd.DataFrame({"YearsExperience": [new_experience]})
    predicted_salary = regressor.predict(prediction_input)
    st.success(f"Predicted salary for {new_experience} years of experience is: {predicted_salary[0]:.2f}")