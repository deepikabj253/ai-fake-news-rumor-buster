from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()


def load_vector_store():
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vector_store = Chroma(
        persist_directory="./chroma_db",
        collection_name="rumor_buster",
        embedding_function=embeddings
    )

    return vector_store


def run_filtered_search():

    vector_store = load_vector_store()

    query = "When will the NovaAI Device launch?"

    # --------------------------------
    # Search ONLY official sources
    # --------------------------------
    official_results = vector_store.similarity_search_with_score(
        query,
        k=3,
        filter={"source_type": "Official"}
    )

    print("\n===== OFFICIAL SOURCE SEARCH =====")

    for i, (doc, score) in enumerate(official_results, start=1):
        print(f"\nResult {i}")
        print(f"Score: {score}")
        print(f"Source Type: {doc.metadata.get('source_type')}")
        print(f"Source: {doc.metadata.get('source')}")
        print(f"Date: {doc.metadata.get('date')}")
        print(f"Content: {doc.page_content[:250]}")

    # --------------------------------
    # Search ONLY rumor/social sources
    # --------------------------------
    rumor_results = vector_store.similarity_search_with_score(
        query,
        k=3,
        filter={"source_type": "Rumor"}
    )

    print("\n===== RUMOR / SOCIAL MEDIA SEARCH =====")

    for i, (doc, score) in enumerate(rumor_results, start=1):
        print(f"\nResult {i}")
        print(f"Score: {score}")
        print(f"Source Type: {doc.metadata.get('source_type')}")
        print(f"Source: {doc.metadata.get('source')}")
        print(f"Date: {doc.metadata.get('date')}")
        print(f"Content: {doc.page_content[:250]}")


if __name__ == "__main__":
    run_filtered_search()