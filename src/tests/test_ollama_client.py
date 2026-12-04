
from src.llm.ollama_client import OllamaClient


def main():

    llm = OllamaClient(model="llama3.2:3b")

    system_prompt = """
    You are an industrial sustainability AI assistant.
    Explain concepts clearly.
    Do not invent numerical data.
    """

    # First question
    answer1 = llm.chat(
        user_prompt="What are Scope 1 emissions?",
        system_prompt=system_prompt
    )

    print("\nQUESTION 1:")
    print("What are Scope 1 emissions?")

    print("\nANSWER 1:")
    print(answer1)

    # Follow-up question
    answer2 = llm.chat(
        user_prompt="Give me three practical examples."
    )

    print("\nQUESTION 2:")
    print("Give me three practical examples.")

    print("\nANSWER 2:")
    print(answer2)

    # Display conversation history
    print("\nCONVERSATION HISTORY:")
    print(llm.get_history())

    # Clear conversation
    llm.reset_conversation()

    print("\nHISTORY AFTER RESET:")
    print(llm.get_history())


if __name__ == "__main__":
    main()
