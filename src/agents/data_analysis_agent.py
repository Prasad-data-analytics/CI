from typing import Any

import pandas as pd

from src.llm.ollama_client import OllamaClient
from src.llm.schemas import DataAnalysisRequest

from src.services.analytics_service import (
    get_emissions_by_category,
    get_top_emitters,
    get_emissions_summary,
    get_monthly_emissions,
)

from src.services.chart_service import (
    create_bar_chart,
    create_line_chart,
    create_pie_chart,
)


class DataAnalysisAgent:
    """
    Interprets a user's emissions-analysis question,
    validates the requested analysis, and executes
    approved Python analytics and chart functions.
    """

    def __init__(self, llm_client=None):
        self.llm = llm_client or OllamaClient(model="llama3.2:3b")

    def interpret_question(self, question: str) -> DataAnalysisRequest:
        system_prompt = """
You are an analytical request interpreter for a CO2 emissions platform.

Convert the user's question into a JSON analysis request.

Supported analysis_type values:
- grouped_emissions
- top_emitters
- monthly_trend
- overall_summary

Supported group_by values:
- plant
- department
- production_line
- product_type
- shift
- primary_fuel
- main_raw_material

Supported metric values:
- total_emissions
- average_emissions

Supported chart_type values:
- bar
- line
- pie
- none

Return only these JSON fields:
analysis_type, group_by, metric, chart_type, plant, top_n, period.

Rules:
1. Do not calculate emissions.
2. Do not invent data, plant names, or results.
3. For top_emitters, use group_by and top_n.
4. For a request about the top plants, set group_by to "plant".
5. The plant field is only for filtering to one specific plant.
6. For top plants, all plants, or emissions by plant, set plant to null.
7. Never put a list of plant names inside the plant field.
8. Only populate plant when the user explicitly asks for one specific plant.
9. Use overall_summary when the user asks for an overall summary.
10. Use monthly_trend when the user asks for a monthly trend.
11. Use grouped_emissions when the user asks to compare categories.
12. If the user does not specify top_n, use 5.
13. If the user does not specify a chart, use "none".
14. Use total_emissions unless the user explicitly asks for average emissions.
15. Use null for fields that are not applicable.

Example:
Question: Show the top five plants by total emissions as a bar chart.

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

        raw_response = self.llm.chat_json(
            user_prompt=question,
            system_prompt=system_prompt,
        )

        return DataAnalysisRequest.model_validate(raw_response)

    def analyze(self, df: pd.DataFrame, question: str) -> dict[str, Any]:
        """
        Execute a validated analysis against the supplied
        DataFrame. The DataFrame must belong to the current
        user's active upload/session.
        """

        if df is None or df.empty:
            raise ValueError("No dataset is available for analysis.")

        if not question or not question.strip():
            raise ValueError("Please enter an analysis question.")

        request = self.interpret_question(question)

        result_df = None
        summary = None
        figure = None

        if request.analysis_type == "top_emitters":
            if not request.group_by:
                raise ValueError(
                    "Please specify which category to rank, such as plant or department."
                )

            if request.metric != "total_emissions":
                raise ValueError(
                    "Top-emitter ranking currently supports total emissions only."
                )

            result_df = get_top_emitters(
                df,
                category_column=request.group_by,
                top_n=request.top_n or 5,
            )

            if request.chart_type == "bar":
                figure = create_bar_chart(
                    result_df,
                    x_column=request.group_by,
                    y_column="total_emissions",
                    title=f"Top {request.top_n or 5} by Total CO2 Emissions",
                )

            elif request.chart_type == "pie":
                figure = create_pie_chart(
                    result_df,
                    names_column=request.group_by,
                    values_column="total_emissions",
                    title="Share of Total CO2 Emissions",
                )

        elif request.analysis_type == "grouped_emissions":
            if not request.group_by:
                raise ValueError(
                    "Please specify a category, such as plant or department."
                )

            result_df = get_emissions_by_category(
                df,
                category_column=request.group_by,
            )

            metric_column = request.metric

            if request.chart_type == "bar":
                figure = create_bar_chart(
                    result_df,
                    x_column=request.group_by,
                    y_column=metric_column,
                    title=f"{request.metric.replace('_', ' ').title()} by {request.group_by.replace('_', ' ').title()}",
                )

            elif request.chart_type == "pie":
                if metric_column != "total_emissions":
                    raise ValueError(
                        "Pie charts are supported for total emissions, not average emissions."
                    )

                figure = create_pie_chart(
                    result_df,
                    names_column=request.group_by,
                    values_column="total_emissions",
                    title=f"Total CO2 Emissions by {request.group_by}",
                )

        elif request.analysis_type == "monthly_trend":
            if request.metric != "total_emissions":
                raise ValueError(
                    "Monthly trend currently supports total emissions only."
                )

            result_df = get_monthly_emissions(
                df,
                plant=request.plant,
            )

            if request.chart_type in ("line", "bar"):
                if request.chart_type == "line":
                    figure = create_line_chart(
                        result_df,
                        x_column="month",
                        y_column="total_emissions",
                        title="Monthly CO2 Emissions Trend",
                    )
                else:
                    figure = create_bar_chart(
                        result_df,
                        x_column="month",
                        y_column="total_emissions",
                        title="Monthly CO2 Emissions",
                    )

        elif request.analysis_type == "overall_summary":
            summary = get_emissions_summary(df)

        return {
            "request": request.model_dump(),
            "data": result_df,
            "summary": summary,
            "figure": figure,
        }