
import plotly.express as px
import pandas as pd


# ==================================================
# 1. BAR CHART
# ==================================================

def create_bar_chart(
    df,
    x_column,
    y_column="total_emissions",
    title="Emissions by Category"
):

    if df.empty:
        raise ValueError("No data available for chart.")

    fig = px.bar(
        df,
        x=x_column,
        y=y_column,
        title=title,
        text_auto=".2s",
        labels={
            x_column: x_column.replace("_", " ").title(),
            y_column: "Emissions (kg CO₂e)"
        }
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_title=x_column.replace("_", " ").title(),
        yaxis_title="Emissions (kg CO₂e)",
        hovermode="x unified"
    )

    return fig


# ==================================================
# 2. LINE CHART
# ==================================================

def create_line_chart(
    df,
    x_column="month",
    y_column="total_emissions",
    title="Monthly Emissions Trend"
):

    if df.empty:
        raise ValueError("No data available for chart.")

    fig = px.line(
        df,
        x=x_column,
        y=y_column,
        title=title,
        markers=True,
        labels={
            x_column: "Month",
            y_column: "Emissions (kg CO₂e)"
        }
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_title="Month",
        yaxis_title="Emissions (kg CO₂e)",
        hovermode="x unified"
    )

    return fig


# ==================================================
# 3. PIE CHART
# ==================================================

def create_pie_chart(
    df,
    names_column,
    values_column="total_emissions",
    title="Emissions Contribution"
):

    if df.empty:
        raise ValueError("No data available for chart.")

    if (df[values_column] < 0).any():
        raise ValueError(
            "Pie charts require non-negative values."
        )

    if df[values_column].sum() <= 0:
        raise ValueError(
            "Total emissions must be positive."
        )

    fig = px.pie(
        df,
        names=names_column,
        values=values_column,
        title=title,
        hole=0.4
    )

    fig.update_layout(
        template="plotly_white"
    )

    return fig
