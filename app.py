import streamlit as st
import os
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

# 1. Page Configuration
st.set_page_config(page_title="Gemini-Style LangChain UI", page_icon="🤖")
st.title("💬 LangChain Chatbot")
st.caption("Powered by Llama-3 on Hugging Face")

# 2. Load Environment Variables
load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

# 3. Setup the Model
@st.cache_resource # This prevents reloading the model every time you click a button
def load_model():
    llm = HuggingFaceEndpoint(
        repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
        task="conversational",
        huggingfacehub_api_token=hf_token,
        max_new_tokens=1024,
        temperature=0.7
    )
    return ChatHuggingFace(llm=llm)

model = load_model()

# 4. Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("Ask me anything..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = model.invoke(prompt)
                full_response = response.content
                st.markdown(full_response)
                # Add assistant response to history
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            except Exception as e:
                st.error(f"Error: {e}")