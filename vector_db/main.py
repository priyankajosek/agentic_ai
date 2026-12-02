import chromadb
import os
from pathlib import Path



from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

load_dotenv()

pdf_path = Path(__file__).parent / "telecom_guide.pdf"
loader = PyPDFLoader(pdf_path)
pages = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000,
                                          chunk_overlap=200,
                                          separators=["\n\n", "\n", " ", ""])

chunks = splitter.split_documents(pages)
print(f"Split into {len(chunks)} chunks.")

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="vector_db", embedding_function=embeddings)
if vectorstore._collection.count() == 0:
    vectorstore.add_documents(chunks)
print(f"Created vector store with {vectorstore._collection.count()} vectors.")

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
test_query = "What is voltE and how does it improve call quality?"
retrieved = retriever.invoke(test_query)

for i, doc in enumerate(retrieved):
    print(f"chunk {i+1}")
    print(f"doc page content:\n{doc.page_content[:500]}...\n")

def format_docs(docs):
    formatted = "\n\n".join([f"Document {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)])
    return formatted

def question_answering(query):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    system_prompt = """
    You are a helpful telecom assistant that answers questions
    based on the provided context only.
    If the answer is not in the context, say so clearly".
    context: {context}
    """
    promt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}")
    ])

    llm = ChatGroq(model="qwen/qwen3.8-27b",
                   reasoning_format="parsed", temperature=0)
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | promt
        | llm
        | StrOutputParser()
    )
    print("Rag chain assembled. Ready to answer questions.")

    print(f"Q: {query} ")
    print("A: ", chain.invoke(query))

if __name__ == "__main__":
    question_answering("How does international roaming work? What would be the charges ?")
    # question_answering("Who is Mahatma Gandhi and what is his contribution to India?")