
from src.llm.ollama_client import OllamaClient


def main():

    llm = OllamaClient(model="llama3.2:3b")

    system_prompt = """
    You are an industrial sustainability AI assistant.

    Identify the user's intent.

    Possible intents:
    - emissions_prediction
    - emissions_calculation
    - document_question
    - general_question

    If information is missing, identify the missing fields.
    Do not invent numerical values.
    """

    user_prompt = """
    I want to predict emissions for Plant A
    for next month.
    """

    result = llm.chat_json(
        user_prompt=user_prompt,
        system_prompt=system_prompt
    )

    print("\nSTRUCTURED LLM RESPONSE:")
    print(result)

    print("\nINTENT:")
    print(result.get("intent"))

    print("\nMISSING INFORMATION:")
    print(result.get("missing_information"))


if __name__ == "__main__":
    main()
