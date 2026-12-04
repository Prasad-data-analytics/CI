
import pandas as pd

from src.agents.data_analysis_agent import DataAnalysisAgent


class FakeLLM:
    """Simulates the structured response from the LLM."""

    def chat_json(self, user_prompt, system_prompt):
        return {
            "analysis_type": "top_emitters",
            "group_by": "plant",
            "metric": "total_emissions",
            "chart_type": "bar",
            "plant": None,
            "top_n": 2,
            "period": None,
        }


def test_top_emitters_analysis():
    df = pd.DataFrame({
        "plant": [
            "Plant A",
            "Plant A",
            "Plant B",
            "Plant B",
            "Plant C",
        ],
        "final_emissions_kgco2e": [
            1000,
            2000,
            3000,
            1500,
            4000,
        ],
    })

    agent = DataAnalysisAgent(llm_client=FakeLLM())

    result = agent.analyze(
        df,
        "Show the top two plants by total emissions as a bar chart.",
    )

    print("\n--- ANALYSIS REQUEST ---")
    print(result["request"])

    print("\n--- ANALYSIS DATA ---")
    print(result["data"])

    print("\n--- CHART ---")
    print(type(result["figure"]))

    assert result["request"]["analysis_type"] == "top_emitters"
    assert len(result["data"]) == 2

    # First-ranked plant
    assert result["data"].iloc[0]["plant"] == "Plant B"
    assert result["data"].iloc[0]["total_emissions"] == 4500

    # Second-ranked plant
    assert result["data"].iloc[1]["plant"] == "Plant C"
    assert result["data"].iloc[1]["total_emissions"] == 4000

    assert result["figure"] is not None

    print("\nData Analysis Agent test passed!")


if __name__ == "__main__":
    test_top_emitters_analysis()
