
from src.llm.schemas import UserIntent
from pydantic import ValidationError


def main():

    # Example of valid LLM output
    valid_response = {
        "intent": "emissions_prediction",
        "plant": "Plant A",
        "period": "next month",
        "missing_information": [
            "electricity_consumption",
            "natural_gas_consumption"
        ]
    }

    try:
        validated_data = UserIntent.model_validate(
            valid_response
        )

        print("VALID RESPONSE")
        print(validated_data)

        print("\nIntent:", validated_data.intent)
        print("Plant:", validated_data.plant)

    except ValidationError as error:
        print("VALIDATION FAILED")
        print(error)

    # Example of invalid LLM output
    invalid_response = {
        "intent": "unknown_task",
        "plant": 12345,
        "period": "next month",
        "missing_information": "electricity"
    }

    try:
        UserIntent.model_validate(invalid_response)

    except ValidationError as error:
        print("\nINVALID RESPONSE DETECTED")
        print(error)


if __name__ == "__main__":
    main()
