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


def format_results(results):
    """Convert retrieved documents into readable evidence text."""

    if not results:
        return "No evidence found."

    return "\n\n".join(
        [
            f"Source Type: {doc.metadata.get('source_type')}\n"
            f"Source: {doc.metadata.get('source')}\n"
            f"Date: {doc.metadata.get('date')}\n"
            f"Content: {doc.page_content}"
            for doc in results
        ]
    )


def fact_check(query):

    vector_store = load_vector_store()

    # ==========================================
    # STEP 1: Retrieve Official Evidence
    # ==========================================

    official_results = vector_store.similarity_search(
        query,
        k=3,
        filter={"source_type": "Official"}
    )

    # ==========================================
    # STEP 2: Retrieve Rumor/Social Evidence
    # ==========================================

    rumor_results = vector_store.similarity_search(
        query,
        k=3,
        filter={"source_type": "Rumor"}
    )

    # Format the retrieved documents
    official_context = format_results(official_results)
    rumor_context = format_results(rumor_results)

    # Combine both types of evidence
    context = f"""
===== OFFICIAL EVIDENCE =====

{official_context}


===== RUMOR / SOCIAL MEDIA EVIDENCE =====

{rumor_context}
"""

    # ==========================================
    # STEP 3: Fact-Checker Prompt
    # ==========================================

    prompt = ChatPromptTemplate.from_template(
        """
You are a strict AI fact checker.

Your job is to compare evidence from different sources
and determine whether the user's claim is supported,
contradicted, or uncertain.

IMPORTANT RULES:

1. Treat sources marked "Official" as the primary evidence.
2. Treat sources marked "Rumor" as unverified claims.
3. Compare the actual factual statements in every source.
4. Compare dates, events, names, numbers, and claims carefully.
5. Do NOT assume a rumor is true simply because it claims
   to quote an official source.
6. Explicitly identify any direct contradiction between
   official evidence and rumor evidence.
7. If an official source says one date and a rumor says
   a different date, clearly identify this as a contradiction.
8. Do not say "there are no contradictions" unless you have
   checked ALL the provided evidence.
9. If even one rumor directly conflicts with an official
   source, mention that contradiction.
10. Give one clear verdict:
    SUPPORTED, CONTRADICTED, or UNCERTAIN.

User Question:
{query}

Evidence:
{context}

Return your answer in exactly this structure:

Verdict: [SUPPORTED / CONTRADICTED / UNCERTAIN]

Official Evidence:
[Summarize the relevant official evidence.]

Rumor Evidence:
[Summarize ALL relevant rumor/social-media evidence,
including claims that disagree with the official evidence.]

Contradictions:
[List every direct contradiction you find.
If a rumor says "tomorrow" while the official source
says December 15, 2026, explicitly identify this difference.]

Final Explanation:
[Give a concise fact-checking conclusion based on the evidence.]
"""
    )

    # ==========================================
    # STEP 4: OpenAI Model
    # ==========================================

    model = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    # ==========================================
    # STEP 5: LangChain Sequential Chain
    # ==========================================

    chain = prompt | model | StrOutputParser()

    response = chain.invoke(
        {
            "query": query,
            "context": context
        }
    )

    return response


# ==============================================
# MAIN
# ==============================================

if __name__ == "__main__":

    query = "When will the NovaAI Device launch?"

    print("\n===== FACT CHECK RESULT =====")

    result = fact_check(query)

    print(result)