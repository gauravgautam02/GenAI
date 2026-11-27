from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=32)

documents = [
    "Kathmandu is the capital of Nepal.",
    "Pokhara is a beautiful city in Nepal.",
    "Lumbini is the birthplace of Lord Buddha.",
    "Chitwan National Park is a UNESCO World Heritage Site.",
    "Mount Everest is the highest peak in the world."
]

embedding_vectors = embedding.embed_documents(documents)

print(str(embedding_vectors))