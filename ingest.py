import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DATA_PATH = "data"
CHROMA_PATH = "chroma_db"
EMBEDDING_MODEL = "nomic-embed-text"

def load_documents():
    """Load documents from the data directory."""
    print(f"Loading documents from {DATA_PATH}...")
    # Load .txt files
    text_loader = DirectoryLoader(DATA_PATH, glob="*.txt", loader_cls=TextLoader)
    text_docs = text_loader.load()
    
    # Load .pdf files
    pdf_loader = DirectoryLoader(DATA_PATH, glob="*.pdf", loader_cls=PyPDFLoader)
    pdf_docs = pdf_loader.load()
    
    docs = text_docs + pdf_docs
    print(f"Loaded {len(docs)} documents.")
    return docs

def split_documents(documents):
    """Split documents into smaller chunks."""
    print("Splitting documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks.")
    return chunks

def save_to_chroma(chunks):
    """Save chunks to ChromaDB."""
    print("Saving to ChromaDB...")
    # Clear out the database first if you want to start fresh each time
    # if os.path.exists(CHROMA_PATH):
    #     import shutil
    #     shutil.rmtree(CHROMA_PATH)

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    
    # Create a new DB from the documents.
    vector_store = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        persist_directory=CHROMA_PATH,
        collection_name="rag_collection" # Optional, but good practice
    )
    
    # In newer versions of langchain-chroma, persistence is often automatic, called by .persist() if needed,
    # but the current standard Chroma implementation usually handles auto-saving.
    print(f"Saved {len(chunks)} chunks to {CHROMA_PATH}.")

def main():
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        print(f"Created {DATA_PATH} directory. Please put your documents there.")
        return

    documents = load_documents()
    if not documents:
        print("No documents found.")
        return

    chunks = split_documents(documents)
    save_to_chroma(chunks)

if __name__ == "__main__":
    main()
