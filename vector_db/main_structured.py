from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# --- Settings ---------------------------------------------------------------
BASE_DIR = Path(__file__).parent
PDF_PATH = BASE_DIR / "telecom_guide.pdf"
DB_DIR = BASE_DIR  # Chroma files (chroma.sqlite3 etc.) are stored next to this file
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "qwen/qwen3.8-27b"
TOP_K = 3  # number of chunks to retrieve per question

SYSTEM_PROMPT = """
You are a helpful telecom assistant that answers questions
based on the provided context only.
If the answer is not in the context, say so clearly.
context: {context}
"""


# --- 1. Load and split the PDF ---------------------------------------------
def load_and_split_pdf(pdf_path):
    """Read the PDF and cut it into overlapping chunks."""
    pages = PyPDFLoader(pdf_path).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000,
                                              chunk_overlap=200,
                                              separators=["\n\n", "\n", " ", ""])
    chunks = splitter.split_documents(pages)
    print(f"Split into {len(chunks)} chunks.")
    return chunks


# --- 2. Create or open the vector database ---------------------------------
def init_vector_db():
    """Open the saved Chroma store; fill it from the PDF only if it is empty."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma(persist_directory=str(DB_DIR), embedding_function=embeddings)

    if vectorstore._collection.count() == 0:
        chunks = load_and_split_pdf(PDF_PATH)
        vectorstore.add_documents(chunks)
        print(f"Created vector store with {vectorstore._collection.count()} vectors.")
    else:
        print(f"Loaded existing vector store with {vectorstore._collection.count()} vectors.")
    return vectorstore


# --- 3. Check retrieval on its own (optional, for learning/debugging) ------
def test_retrieval(vectorstore, query):
    """Print the chunks the retriever finds for a query, without calling the LLM."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    for i, doc in enumerate(retriever.invoke(query)):
        print(f"chunk {i+1}")
        print(f"doc page content:\n{doc.page_content[:500]}...\n")


# --- 4. Build the RAG chain -------------------------------------------------
def format_docs(docs):
    """Join the retrieved chunks into one string for the prompt."""
    return "\n\n".join(f"Document {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs))


def build_rag_chain(vectorstore):
    """retriever -> prompt -> LLM -> plain text answer."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    llm = ChatGroq(model=LLM_MODEL, reasoning_format="parsed", temperature=0)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    print("Rag chain assembled. Ready to answer questions.")
    return chain


# --- 5. Ask a question ------------------------------------------------------
def question_answering(chain, query):
    print(f"Q: {query}")
    print("A:", chain.invoke(query))


if __name__ == "__main__":
    vectorstore = init_vector_db()

    # test_retrieval(vectorstore, "What is voltE and how does it improve call quality?")

    chain = build_rag_chain(vectorstore)
    question_answering(chain, "How does international roaming work? What would be the charges ?")
    # question_answering(chain, "Who is Mahatma Gandhi and what is his contribution to India?")
