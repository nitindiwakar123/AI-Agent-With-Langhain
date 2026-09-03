from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

response = llm.invoke([
    ("system", "you are a helpful assistant who gives answers in one sentence"),
    ("human", "Write a single tagline for my coffee shop?")
])
print(response.text)