
from src.llm.ollama_client import OllamaClient
from src.llm.schemas import DataAnalysisRequest


# 1. Initialize LLM client
llm = OllamaClient(model="llama3.2:3b")


# 2. Define system instructions
system_prompt = """
You are an analytical request interpreter
for a CO2 Intelligence Platform.

Your job is to understand the user's analytical
question and convert it into structured JSON.

Supported analysis types:

1. grouped_emissions
2. top_emitters
3. monthly_trend
4. overall_summary

Supported grouping columns:

- plant
- department
- production_line
- product_type
- shift
- primary_fuel
- main_raw_material

Supported metrics:

- total_emissions
- average_emissions

Supported chart types:

- bar
- line
- pie
- none

Rules:

1. Return JSON only.
2. Never calculate emissions.
3. Never invent dataset values.
4. Use top_emitters when the user asks for
   highest, lowest, or top categories.
5. Use monthly_trend for monthly analysis.
6. Use overall_summary for overall KPIs.
7. Use grouped_emissions for category aggregation.
8. Default top_n to 5.
9. Default chart_type to none if no chart is requested.
10. Use only supported field values.
11. If a required grouping dimension is unclear,
    do not invent one.
12. The plant field is ONLY for filtering by one specific plant.

13. If the user asks for top plants, all plants,
    or emissions by plant, set plant to null.

14. Never put a list of plant names inside the plant field.

15. For top_emitters, use group_by to identify
    the category and top_n to determine the number
    of results.

16. Only populate plant when the user explicitly
    requests analysis for one specific plant.

Return these fields:

analysis_type
group_by
metric
chart_type
plant
top_n
period

Do not include an intent field.

Example:

Question:
Show the top five plants by emissions.

JSON:
{
    "analysis_type": "top_emitters",
    "group_by": "plant",
    "metric": "total_emissions",
    "chart_type": "bar",
    "plant": null,
    "top_n": 5,
    "period": null
}
"""


# 3. Ask the user question
user_question = (
    "Show the top five plants by total emissions "
    "as a bar chart."
)


# 4. Generate structured output
raw_response = llm.chat_json(
    user_prompt=user_question,
    system_prompt=system_prompt
)


print("\n--- RAW LLM RESPONSE ---")
print(raw_response)


# 5. Validate using Pydantic
validated_request = DataAnalysisRequest.model_validate(
    raw_response
)


print("\n--- VALIDATED ANALYSIS REQUEST ---")
print(validated_request.model_dump())


# 6. Display extracted information
print("\n--- EXTRACTED INFORMATION ---")


print("Analysis:", validated_request.analysis_type)
print("Group by:", validated_request.group_by)
print("Metric:", validated_request.metric)
print("Chart:", validated_request.chart_type)
print("Top N:", validated_request.top_n)
