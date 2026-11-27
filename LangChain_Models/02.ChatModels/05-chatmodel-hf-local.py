
from langchain_huggingface import HuggingFacePipeline
from langchain_huggingface import ChatHuggingFace
import os



llm = HuggingFacePipeline.from_model_id(
    model_id='meta-llama/Llama-3.3-70B-Instruct',
    task='text-generation',
    pipeline_kwargs={
        'temperature': 0.5,
        'max_new_tokens': 100
    }
)
model = ChatHuggingFace(llm)

result = model.invoke("Who was the first Prime Minister of Nepal?")
print(result.content)