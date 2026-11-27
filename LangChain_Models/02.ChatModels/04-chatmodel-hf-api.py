from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",
    task="text-generation",
    temperature=0
)

chat = ChatHuggingFace(llm=llm)

response = chat.invoke("Who was the first Prime Minister of Nepal?")
print(response.content)