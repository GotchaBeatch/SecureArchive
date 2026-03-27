import os
from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import (
    DirectoryLoader, 
    TextLoader, 
    PyMuPDFLoader, 
    Docx2txtLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma #Local vector store in ram with disk persistence, alternatives are external vector db
from langchain_community.embeddings import HuggingFaceEmbeddings

from clean_text import clean_text


DOCUMENTS_PATH = os.getenv("DOCUMENTS_PATH", "./documents")
DB_PATH = os.getenv("DB_PATH", "./chroma_db")

def get_vectorstore():
    """Returns a vector store, loading from disk if available, otherwise creating it."""

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2", model_kwargs={'device': 'cpu'}) 
    #Automatically downloads model first time and runs locally on CPU to keep GPU free for vLLM
    
    if os.path.exists(DB_PATH) and os.listdir(DB_PATH):
        print(f"Loading existing vector store from {DB_PATH}...")
        return Chroma(persist_directory=DB_PATH, embedding_function=embeddings, collection_name="agent_rag_db")
    
    print("Creating new vector store...")

    if not os.path.exists(DOCUMENTS_PATH):
        os.makedirs(DOCUMENTS_PATH)
        print(f"Created directory {DOCUMENTS_PATH}. Please add .txt files there.")
        return Chroma(persist_directory=DB_PATH, embedding_function=embeddings, collection_name="agent_rag_db")

    print(f"Loading documents from {DOCUMENTS_PATH}...")
    
    # Define mapping of extensions to loaders
    loaders = {
        ".txt": TextLoader,
        ".pdf": PyMuPDFLoader,
        ".docx": Docx2txtLoader,
        ".doc": Docx2txtLoader,
    }

    docs = []
    for extention, loader_class in loaders.items():
        loader = DirectoryLoader(
            DOCUMENTS_PATH, 
            glob=f"**/*{extention}", 
            loader_cls=loader_class,
            silent_errors=True
        )
        docs.extend(loader.load())
    
    if not docs:
        print(f"No documents found in {DOCUMENTS_PATH}.")
        return Chroma(persist_directory=DB_PATH, embedding_function=embeddings, collection_name="agent_rag_db")

    print(f"Loaded {len(docs)} documents. Applying cleaning filters...")
    
    # Preprocessing: Sanitize the raw content before splitting
    for doc in docs:
        doc.page_content = clean_text(doc.page_content)
    
    print("Preprocessing complete.")
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    vectorstore = Chroma.from_documents(
        documents=splits, 
        embedding=embeddings,
        collection_name="agent_rag_db",
        persist_directory=DB_PATH
    )

    return vectorstore