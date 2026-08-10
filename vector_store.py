import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from chunking import create_all_chunks

load_dotenv()


def create_vector_store():

    pdf_path = "data/whitepaper.pdf"
    csv_path = "data/internal_logs.csv"
    json_path = "data/social_posts.json"

    # Create chunks
    chunks = create_all_chunks(
        pdf_path,
        csv_path,
        json_path
    )

    # Create OpenAI embeddings
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    # Store vectors locally in Chroma
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db",
        collection_name="rumor_buster"
    )

    print(f"Total chunks stored: {len(chunks)}")
    print("Chroma vector store created successfully.")

    # -----------------------------
    # #5 Vector Health Check
    # -----------------------------
    test_query = "What does the document say about the rumor?"

    results_with_scores = vector_store.similarity_search_with_score(
        test_query,
        k=3
    )

    print("\n--- Vector Health Check ---")
    print(f"Sample query: {test_query}")
    print(f"Results returned: {len(results_with_scores)}")

    for i, (doc, score) in enumerate(results_with_scores, start=1):
        print(f"\nResult {i}")
        print(f"Score: {score}")
        print(f"Source type: {doc.metadata.get('source_type')}")
        print(f"Date: {doc.metadata.get('date')}")
        print(f"Content: {doc.page_content[:150]}...")

    return vector_store


if __name__ == "__main__":
    create_vector_store()