from src.llm.schemas import DataAnalysisRequest

request = DataAnalysisRequest(
    intent="data_analysis",
    analysis_type="top_emitters",
    group_by="plant",
    metric="total_emissions",
    chart_type="bar",
    top_n=5
)

print("Validated analysis request:")
print(request.model_dump())

print("\nIntent:", request.intent)
print("Analysis:", request.analysis_type)
print("Group by:", request.group_by)
print("Chart:", request.chart_type)