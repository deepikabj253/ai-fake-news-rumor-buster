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


def ask_ai(question, chat_history):

    vector_store = load_vector_store()

    # Search official sources
    official_results = vector_store.similarity_search(
        question,
        k=3,
        filter={"source_type": "Official"}
    )

    # Search rumor/social media sources
    rumor_results = vector_store.similarity_search(
        question,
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
You are an AI Fake News and Rumor Buster.

Your job is to answer user questions using the
provided evidence.

IMPORTANT RULES:

1. Official sources are the primary evidence.
2. Rumor/social-media sources are unverified.
3. Compare the sources carefully.
4. Identify direct contradictions.
5. Never treat a rumor as fact simply because
   it claims to quote an official source.
6. Use the conversation history when answering
   follow-up questions.
7. Do not invent information.
8. If the evidence does not contain the answer,
   clearly say that there is not enough evidence.

Evidence:

{context}
"""
            ),
            MessagesPlaceholder(variable_name="chat_history"),
            (
                "human",
                "{question}"
            )
        ]
    )

    model = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    chain = prompt | model | StrOutputParser()

    answer = chain.invoke(
        {
            "question": question,
            "context": context,
            "chat_history": chat_history
        }
    )

    return answer


def main():

    print("\n==============================================")
    print("       AI FAKE NEWS & RUMOR BUSTER")
    print("==============================================")
    print("Ask questions about the provided evidence.")
    print("Type 'exit' or 'quit' to stop.")
    print("==============================================\n")

    chat_history = []

    while True:

        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("\nGoodbye!")
            break

        if not question:
            continue

        try:

            answer = ask_ai(
                question,
                chat_history
            )

            print("\nAI:")
            print(answer)
            print()

            # Save conversation for memory
            chat_history.append(
                HumanMessage(content=question)
            )

            chat_history.append(
                AIMessage(content=answer)
            )

        except Exception as e:

            print("\nError:", e)
            print()


if __name__ == "__main__":
    main()