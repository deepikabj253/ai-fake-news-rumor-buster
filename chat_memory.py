from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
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


def fact_check_with_memory(query, chat_history):

    vector_store = load_vector_store()

    # Retrieve official evidence
    official_results = vector_store.similarity_search(
        query,
        k=3,
        filter={"source_type": "Official"}
    )

    # Retrieve rumor/social-media evidence
    rumor_results = vector_store.similarity_search(
        query,
        k=3,
        filter={"source_type": "Rumor"}
    )

    official_context = format_results(official_results)
    rumor_context = format_results(rumor_results)

    context = f"""
===== OFFICIAL EVIDENCE =====

{official_context}

===== RUMOR / SOCIAL MEDIA EVIDENCE =====

{rumor_context}
"""

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are a strict AI fact checker.

Use the conversation history and the provided evidence
to answer the user's question.

Rules:
1. Official sources are primary evidence.
2. Rumor sources are unverified.
3. Compare claims carefully.
4. Identify direct contradictions.
5. Use previous conversation context when answering
   follow-up questions.
6. Do not invent information.

Evidence:

{context}
"""
            ),
            MessagesPlaceholder(variable_name="chat_history"),
            (
                "human",
                "{query}"
            )
        ]
    )

    model = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    chain = prompt | model | StrOutputParser()

    response = chain.invoke(
        {
            "query": query,
            "context": context,
            "chat_history": chat_history
        }
    )

    return response


if __name__ == "__main__":

    chat_history = []

    # First question
    question1 = "When will the NovaAI Device launch?"

    answer1 = fact_check_with_memory(
        question1,
        chat_history
    )

    print("\n===== USER =====")
    print(question1)

    print("\n===== AI =====")
    print(answer1)

    # Save conversation
    chat_history.append(
        HumanMessage(content=question1)
    )

    chat_history.append(
        AIMessage(content=answer1)
    )

    # Follow-up question
    question2 = "Who started this rumor?"

    answer2 = fact_check_with_memory(
        question2,
        chat_history
    )

    print("\n===== USER =====")
    print(question2)

    print("\n===== AI =====")
    print(answer2)