
import pandas as pd

from src.services.chart_service import (
    create_bar_chart,
    create_line_chart,
    create_pie_chart
)

# Sample analytics results
plant_data = pd.DataFrame({
    "plant": ["Plant A", "Plant B", "Plant C"],
    "total_emissions": [3000, 4500, 4000]
})

monthly_data = pd.DataFrame({
    "month": ["2026-01", "2026-02", "2026-03"],
    "total_emissions": [3000, 4500, 4000]
})


# Test 1: Bar chart
bar_fig = create_bar_chart(
    plant_data,
    x_column="plant",
    title="Emissions by Plant"
)

print("Bar chart created:", type(bar_fig).__name__)


# Test 2: Line chart
line_fig = create_line_chart(
    monthly_data
)

print("Line chart created:", type(line_fig).__name__)


# Test 3: Pie chart
pie_fig = create_pie_chart(
    plant_data,
    names_column="plant"
)

print("Pie chart created:", type(pie_fig).__name__)


# Save charts for visual inspection
bar_fig.write_html("bar_chart.html")
line_fig.write_html("line_chart.html")
pie_fig.write_html("pie_chart.html")

print("\nAll charts generated successfully.")
