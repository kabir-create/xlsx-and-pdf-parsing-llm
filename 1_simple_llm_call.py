import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatOpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    model="meta-llama/llama-3-8b-instruct"
)

prompt = PromptTemplate.from_template("{question}")
parser = StrOutputParser()

# Chain
chain = prompt | llm | parser

result = chain.invoke({
    "question": "What is the capital of Peru?"
})

print(result)
