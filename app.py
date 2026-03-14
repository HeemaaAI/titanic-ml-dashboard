import streamlit as st
import pandas as pd
import pickle
import seaborn as sns
import matplotlib.pyplot as plt

model = pickle.load(open("models\model.pkl","rb"))

df = pd.read_csv("train.csv")

st.set_page_config(page_title="Titanic Dashboard",layout="wide")

st.title("🚢 Titanic Machine Learning Dashboard")

page = st.sidebar.selectbox(
"Navigation",
["Home","EDA","Prediction","Model Performance","Dataset"]
)

# HOME
if page == "Home":

    st.header("Project Overview")

    st.write("""
    This dashboard predicts survival on the Titanic using Machine Learning.
    """)

    st.write("Dataset Shape:",df.shape)

    st.dataframe(df.head())

# EDA
elif page == "EDA":

    st.header("Exploratory Data Analysis")

    fig,ax = plt.subplots()

    sns.countplot(x="Sex",hue="Survived",data=df,ax=ax)

    st.pyplot(fig)

    fig,ax = plt.subplots()

    sns.countplot(x="Pclass",hue="Survived",data=df,ax=ax)

    st.pyplot(fig)

    fig,ax = plt.subplots()

    sns.histplot(df["Age"],bins=30,ax=ax)

    st.pyplot(fig)

# PREDICTION
elif page == "Prediction":

    st.header("Predict Survival")

    pclass = st.selectbox("Passenger Class",[1,2,3])

    sex = st.selectbox("Sex",["male","female"])

    age = st.slider("Age",1,80)

    fare = st.slider("Fare",0,500)

    sex = 0 if sex=="male" else 1

    data = [[pclass,sex,age,fare]]

    if st.button("Predict"):

        prediction = model.predict(data)

        if prediction[0] == 1:

            st.success("Passenger Survived")

        else:

            st.error("Passenger Did Not Survive")

# MODEL PERFORMANCE
elif page == "Model Performance":

    st.header("Model Information")

    st.write("Model Used: Random Forest")

    st.write("Features Used:")

    st.write(["Pclass","Sex","Age","Fare"])

# DATASET
elif page == "Dataset":

    st.header("Dataset Viewer")

    st.dataframe(df)
