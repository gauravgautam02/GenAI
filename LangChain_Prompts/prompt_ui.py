from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

st.header("Research Tool")

user_input = st.text_input("Enter your prompt:")

if st.button("Submit"):
    st.text("Some Random Text")



#Run code    
# streamlit run prompt_ui.py
