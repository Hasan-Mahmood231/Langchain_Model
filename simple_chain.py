# from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
# from dotenv import load_dotenv
# from langchain_core.prompts import PromptTemplate   
# from langchain_core.output_parsers import StrOutputParser

# load_dotenv()

# prompt = PromptTemplate(
#     template='Generate the 5 motivational quotes about the {topic}.' ,
#     input_variables=['topic']
# )

# # 2. Configure the LLM for LONG responses
# llm = HuggingFaceEndpoint(
#     repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
#     task="conversational",
#     huggingfacehub_api_token=hf_token,
#     max_new_tokens=1024,
#     temperature=0.7,     
#     top_p=0.95,
# )

# model = ChatHuggingFace(llm=llm)

# parser = StrOutputParser()

# chain = prompt | model | parser 

# result = chain.invoke({'topic': 'success'})
# print(result)

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os

load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

# 1. Use a non-gated model to avoid "Access Denied" errors
# Mistral is very similar to Llama but doesn't require "Requesting Access"
repo_id = "mistralai/Mistral-7B-Instruct-v0.3"

llm = HuggingFaceEndpoint(
    repo_id=repo_id,
    task="text-generation", # Change this to text-generation
    huggingfacehub_api_token=hf_token,
    max_new_tokens=512,      # Reduced to stay under free limits
    temperature=0.7,
)

# This is where the error happens because it tries to download the tokenizer
model = ChatHuggingFace(llm=llm)

# The rest of your chain...