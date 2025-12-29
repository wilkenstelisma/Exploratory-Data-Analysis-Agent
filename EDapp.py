# Install Streamlit
# !pip install streamlit

# Basic imports
import os
import streamlit as st
import pandas as pd

st.title('Interactive Data Analysis with Langchain and Groq')

# You can add more Streamlit elements here as needed
# st.write('Upload your CSV file to get started.')

# Securely input GROQ API Key
groq_api_key = st.sidebar.text_input('Groq API Key', type='password')
st.sidebar.link_button("Get a Groq API Key", "https://console.groq.com/keys")

# Set the API key in environment variables if provided
if groq_api_key:
    os.environ["GROQ_API_KEY"] = groq_api_key
    st.sidebar.success('Groq API Key set successfully!')
else:
    st.sidebar.warning('Please enter your Groq API Key.')

# Allow user to upload CSV or Excel file
uploaded_file = st.file_uploader("Upload your CSV or Excel file", type=["csv", "xlsx"])

if uploaded_file is not None:
    # Read the uploaded file into a DataFrame
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith('.xlsx'):
            df = pd.read_excel(uploaded_file)
        st.success("File uploaded successfully!")
        st.write("First 5 rows of your data:")
        st.dataframe(df.head())
    except Exception as e:
        st.error(f"Error reading file: {e}")
        df = None
else:
    # Load the default dataset if no file is uploaded
    st.info("No file uploaded. Loading default dataset.")
    df = pd.read_csv('https://hastie.su.domains/ElemStatLearn/datasets/SAheart.data')
    st.write("First 5 rows of default data:")
    st.dataframe(df.head())

# Store the DataFrame in session state for persistence
if df is not None:
    st.session_state['df'] = df
else:
    st.session_state['df'] = None

# Uncomment imports for agent creation and LLM
from langchain_experimental.agents.agent_toolkits.pandas.base import create_pandas_dataframe_agent
from langchain_groq import ChatGroq

# Initialize the LangChain agent if API key and DataFrame are available
if groq_api_key and st.session_state['df'] is not None:
    try:
        llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=groq_api_key)
        agent = create_pandas_dataframe_agent(
            llm,
            st.session_state['df'],
            verbose=True,
            allow_dangerous_code=True,
            handle_parsing_errors=True,
            max_iterations=34000,
            max_execution_time=240.0
        )
        st.session_state['agent'] = agent
        st.success("LangChain agent initialized successfully!")
    except Exception as e:
        st.error(f"Error initializing LangChain agent: {e}")
else:
    st.warning("Please provide a Groq API Key and upload a dataset to initialize the agent.")

# User query input
user_query = st.text_input('Enter your question about the dataset:')

# Submit button
submit_button = st.button('Submit Query')

# Process user query
if submit_button and user_query and 'agent' in st.session_state and st.session_state['agent'] is not None:
    status_placeholder = st.empty()
    result_container = st.container()

    try:
        # Clear any existing plots before generating a new one
        import matplotlib.pyplot as plt
        plt.close('all')

        with status_placeholder, st.spinner("Processing your query..."):
            response = st.session_state['agent'].run(user_query)

        status_placeholder.success("Query processed!")

        with result_container:
            st.markdown("**Agent's Response:**")
            st.write(response)

            # Check for and display any generated matplotlib figures
            if plt.get_fignums():
                st.markdown("**Generated Plot:**")
                st.pyplot(plt)
                plt.close('all') # Close the figure to free up memory

    except Exception as e:
        status_placeholder.empty()
        st.error(f"An error occurred while processing your query: {e}")
        if 'plt' in locals() and plt.get_fignums():
            plt.close('all') # Ensure plots are closed even on error
elif submit_button and (not user_query or 'agent' not in st.session_state or st.session_state['agent'] is None):
    st.warning("Please enter a query and ensure the agent is initialized (Groq API Key provided and dataset loaded).")
