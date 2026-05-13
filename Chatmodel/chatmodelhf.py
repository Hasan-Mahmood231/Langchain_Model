import os
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

# 1. Load environment
load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

# 2. Configure the LLM for LONG responses
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    task="conversational",
    huggingfacehub_api_token=hf_token,
    max_new_tokens=1024,
    temperature=0.7,     
    top_p=0.95,
)

model = ChatHuggingFace(llm=llm)

print("Querying for a detailed response...")

try:
    result = model.invoke("Provide a detailed historical and cultural overview of Paris, including its importance in Europe.")
    
    print("\n" + "="*50)
    print("DETAILED RESPONSE:")
    print("="*50 + "\n")
    print(result.content)
    
except Exception as e:
    print(f"Error: {e}")