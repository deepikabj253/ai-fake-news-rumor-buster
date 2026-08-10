from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


def load_vector_store():
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    return Chroma(
        persist_directory="./chroma_db",
        collection_name="rumor_buster",
        embedding_function=embeddings
    )


def fact_check(query):

    vector_store = load_vector_store()

    # Retrieve official evidence
    official_results = vector_store.similarity_search(
        query,
        k=3,
        filter={"source_type": "Official"}
    )

    # Retrieve rumor evidence
    rumor_results = vector_store.similarity_search(
        query,
        k=3,
        filter={"source_type": "Rumor"}
    )

    def format_results(results):
        return "\n\n".join(
            [
                f"Source Type: {doc.metadata.get('source_type')}\n"
                f"Source: {doc.metadata.get('source')}\n"
                f"Date: {doc.metadata.get('date')}\n"
                f"Content: {doc.page_content}"
                for doc in results
            ]
        )

    official_context = format_results(official_results)
    rumor_context = format_results(rumor_results)

    context = f"""
===== OFFICIAL EVIDENCE =====

{official_context}

===== RUMOR / SOCIAL MEDIA EVIDENCE =====

{rumor_context}
"""

    prompt = ChatPromptTemplate.from_template(
        """
You are a strict AI fact checker.

Compare the official and rumor evidence carefully.

Rules:
- Official sources are primary evidence.
- Rumor sources are unverified.
- Identify direct contradictions.
- Do not accept a rumor simply because it
  claims to quote an official source.

Question:
{query}

Evidence:
{context}

Give a clear verdict:
SUPPORTED, CONTRADICTED, or UNCERTAIN.

Explain the evidence and contradictions.
"""
    )

    model = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    chain = prompt | model | StrOutputParser()

    return chain.invoke(
        {
            "query": query,
            "context": context
        }
    )


def run_test(test_number, query, expected_words):

    print(f"\n===== TEST {test_number} =====")
    print(f"Query: {query}")

    result = fact_check(query)

    print("\nAI Response:")
    print(result)

    result_lower = result.lower()

    passed = all(
        word.lower() in result_lower
        for word in expected_words
    )

    if passed:
        print("\nPASS")
        return True
    else:
        print("\nFAIL")
        return False


if __name__ == "__main__":

    results = []

    # Test 1: Official launch date
    results.append(
        run_test(
            1,
            "When is the official launch date of the NovaAI Device?",
            ["December 15, 2026"]
        )
    )

    # Test 2: Deliberate contradiction
    results.append(
        run_test(
            2,
            "Is the claim that the NovaAI Device is launching tomorrow true?",
            ["contradict"]
        )
    )

    # Test 3: Rumor source
    results.append(
        run_test(
            3,
            "Who started the rumor that the NovaAI Device is launching early?",
            ["techrumor247"]
        )
    )

    print("\n==============================")
    print("SANITY CHECK SUMMARY")
    print("==============================")

    for i, passed in enumerate(results, start=1):
        print(f"Test {i}: {'PASS' if passed else 'FAIL'}")

    if all(results):
        print("\nOverall: PASS")
    else:
        print("\nOverall: FAIL")