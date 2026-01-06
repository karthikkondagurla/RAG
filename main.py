import argparse
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

CHROMA_PATH = "chroma_db"
LLM_MODEL = "qwen3:4b"
EMBEDDING_MODEL = "nomic-embed-text"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

def main():
    # Create CLI to easily query
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text

    # Prepare the DB.
    embedding_function = OllamaEmbeddings(model=EMBEDDING_MODEL)
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function, collection_name="rag_collection")

    # Search the DB.
    results = db.similarity_search_with_relevance_scores(query_text, k=1)
    if not results or results[0][1] < 0.2: # relevance score threshold might need tuning for Ollama embeddings
        # Sometimes Ollama embeddings have different score distributions.
        # If low matches, you can just remove the threshold or lower it.
        print("No matches found or low relevance.")
        # Proceeding anyway to show what was found if debugging
        # return 

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    
    # Prompt Template
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)

    # Initialize LLM
    model = ChatOllama(model=LLM_MODEL)
    
    print(f"\n--- Context (Top {len(results)}) ---\n")
    print(context_text)
    print("\n--- Answer ---\n")
    
    # Get Response
    print("Generating answer...", end="", flush=True)
    chunks = model.stream(prompt)
    for chunk in chunks:
        print(chunk.content, end="", flush=True)
    print()

if __name__ == "__main__":
    main()
