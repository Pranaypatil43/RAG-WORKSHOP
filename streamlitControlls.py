import streamlit as st
import pandas as pd

st.title("This is my first chatbot using ollama and Gemma2:9b")
input_text = st.text_input("Enter your question:")

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.dataframe(data)

name = st.text_input("Enter your name:")
if st.button("greet"):
    st.success(f"Hello, {name}!")

st.header("This is a header")
st.subheader("This is a subheader")
st.markdown("**Bold**, *Italic*, `code`, [link](https://streamlit.io)")
st.code("for i in range(5):\n    print(i)", language="python")

username = st.text_input("What's your name?")
submitted = st.button("Submit")
st.text_area("write something...")
st.number_input("Enter a number:", min_value=0, max_value=100, value=50)
st.slider("Select a range:", min_value=0, max_value=100, value=(25, 75))
st.selectbox("Choose an option:", ["Option 1", "Option 2", "Option 3"])
st.multiselect("Select multiple options:", ["Option A", "Option B", "Option C"])
st.radio("Choose one:", ["Option X", "Option Y", "Option Z"])
st.checkbox("Check me out!")

option = st.radio("Choose a view:", ["Show Chart", "Show Table"])
if option == "Show Chart":
    st.write("Chart would appear here")
else:
    st.write("Table would appear here")

if submitted:
    st.success(f"Welcome, {username}!")