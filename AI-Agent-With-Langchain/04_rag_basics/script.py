from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_chroma import Chroma
from dotenv import load_dotenv
from chromadb import Client

load_dotenv()

pdf_path = "telecom_guide.pdf"

loader = PyPDFLoader(pdf_path)
content = loader.load()


# print(len(content))
# print(content[0].page_content[:500])

splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=100,
    separators=["\n\n", "\n", ".", " "],
)

chunks = splitter.split_documents(content)
# print(len(chunks))

vector_store = Chroma.from_documents(chunks)

# print(vector_store._collection.count())

retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# test_query = "What is VoLTE and how does it improve call quality?"

# retrieved = retriever.invoke(test_query)

# for document in retrieved:
    # print(document)
    # print("___________________________________")
 
def format_docs(docs):
    return "\n\n---\n\n".join(doc.page_content for doc in docs) 
    
SYSTEM_PROMPT = """
You are a helpful telecom assistant.
Answer the question using ONLY the context provided below.
If the context does not contain enough information, say so clearly

Context:
{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}"),
])


llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("RAG chain assembled.")

question = "How does international roaming work and what charges should I expect?"

result = chain.invoke(question)
print(result)