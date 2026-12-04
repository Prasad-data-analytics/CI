
# ==========================================
# 1. PROJECT ROOT CONFIGURATION
# ==========================================

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ==========================================
# 2. LIBRARY IMPORTS
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np


# ==========================================
# 3. PROJECT IMPORTS
# ==========================================

from src.services.evaluation_service import evaluate_predictions
from src.agents.data_analysis_agent import DataAnalysisAgent

from src.services.analytics_service import (
    get_emissions_by_category,
    get_top_emitters,
    get_emissions_summary,
    get_monthly_emissions
)

from src.services.chart_service import (
    create_bar_chart,
    create_line_chart,
    create_pie_chart
)
# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.services.cleaning_service import (
    assess_data_quality,
    clean_dataset
)

from src.services.prediction_service import (
    predict_emissions,
    get_prediction_summary
)


# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CO2 Intelligence Platform",
    page_icon="🌱",
    layout="wide"
)


# --------------------------------------------------
# 3. APPLICATION HEADER
# --------------------------------------------------

st.title("🌱 CO₂ Intelligence Platform")

st.write(
    "Enterprise platform for carbon emissions "
    "assessment, prediction and intelligence."
)

st.divider()


# --------------------------------------------------
# 4. SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Data Upload",
        "Data Cleaning",
        "Emissions Prediction",
        "AI Assistant"
    ]
)


# ==================================================
# 5. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.header("CO₂ Emissions Analytics Dashboard")

    st.write(
        "Analyze emissions across manufacturing plants, "
        "departments, products and operational dimensions."
    )

    if "prediction_results" not in st.session_state:

        st.warning(
            "Generate emissions predictions first "
            "to activate the dashboard."
        )

    else:

        results = st.session_state["prediction_results"]

        # Prefer actual-or-predicted final emissions
        emission_column = "final_emissions_kgco2e"

        if emission_column not in results.columns:

            st.error(
                "Final emissions are unavailable. "
                "Generate predictions again."
            )

        else:

            # Overall KPIs
            total_emissions = results[emission_column].sum()
            average_emissions = results[emission_column].mean()

            st.subheader("Emissions Overview")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Emissions",
                f"{total_emissions:,.2f} kgCO₂e"
            )

            col2.metric(
                "Average Emissions",
                f"{average_emissions:,.2f} kgCO₂e"
            )

            col3.metric(
                "Records Analyzed",
                f"{len(results):,}"
            )

            st.divider()

            # Interactive categorical analysis
            
            # ==========================================
            # REUSABLE ANALYTICS AND INTERACTIVE CHARTS
            # ==========================================

            st.subheader("Interactive Emissions Analysis")

            # Select analysis category
            categorical_columns = [
                "plant",
                "department",
                "production_line",
                "product_type",
                "shift",
                "primary_fuel",
                "main_raw_material"
            ]

            available_categories = [
                column
                for column in categorical_columns
                if column in results.columns
            ]

            if available_categories:

                col1, col2, col3 = st.columns(3)

                with col1:
                    selected_category = st.selectbox(
                        "Analysis Category",
                        available_categories
                    )

                with col2:
                    selected_metric = st.selectbox(
                        "Analysis Metric",
                        [
                            "Total Emissions",
                            "Average Emissions"
                        ]
                    )

                with col3:
                    chart_options = (
                        ["Bar", "Pie"]
                        if selected_metric == "Total Emissions"
                        else ["Bar"]
                    )

                    selected_chart = st.selectbox(
                        "Chart Type",
                        chart_options
                    )

                # Calculate using analytics service
                category_data = get_emissions_by_category(
                    results,
                    selected_category
                )

                if selected_metric == "Average Emissions":
                    y_column = "average_emissions"
                else:
                    y_column = "total_emissions"

                st.write(
                    f"{selected_metric} by "
                    f"{selected_category.replace('_', ' ').title()}"
                )

                # Generate chart using chart service
                if selected_chart == "Bar":

                    fig = create_bar_chart(
                        category_data,
                        x_column=selected_category,
                        y_column=y_column,
                        title=f"{selected_metric} by {selected_category.title()}"
                    )

                else:

                    fig = create_pie_chart(
                        category_data,
                        names_column=selected_category,
                        values_column=y_column,
                        title=f"Emissions Contribution by {selected_category.title()}"
                    )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                # Display exact calculated values
                st.subheader("Detailed Analytics")

                st.dataframe(
                    category_data,
                    use_container_width=True
                )

                # Top emitting categories
                st.subheader("Top Five Emitting Categories")

                top_categories = get_top_emitters(
                    results,
                    category_column=selected_category,
                    top_n=5
                )

                st.dataframe(
                    top_categories,
                    use_container_width=True
                )

            st.divider()

            # ==========================================
            # MONTHLY EMISSIONS ANALYSIS
            # ==========================================

            st.subheader("Monthly Emissions Trends")

            if "date" in results.columns:

                plant_options = ["All Plants"]

                if "plant" in results.columns:
                    plant_options += sorted(
                        results["plant"]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                selected_plant = st.selectbox(
                    "Filter Monthly Analysis by Plant",
                    plant_options
                )

                try:

                    if selected_plant == "All Plants":
                        monthly_data = get_monthly_emissions(
                            results
                        )
                    else:
                        monthly_data = get_monthly_emissions(
                            results,
                            plant=selected_plant
                        )

                    monthly_fig = create_line_chart(
                        monthly_data,
                        title=f"Monthly Emissions - {selected_plant}"
                    )

                    st.plotly_chart(
                        monthly_fig,
                        use_container_width=True
                    )

                    st.subheader("Monthly Emissions Data")

                    st.dataframe(
                        monthly_data,
                        use_container_width=True
                    )

                except ValueError as error:

                    st.info(str(error))

            else:

                st.info(
                    "Monthly analysis requires a date column."
                )


            # Highest emitting records
            st.subheader("Highest Emitting Records")

            top_records = results.nlargest(
                10,
                emission_column
            )

            st.dataframe(
                top_records,
                use_container_width=True
            )

            # Download analytics dataset
            csv_data = results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Analytics Dataset",
                data=csv_data,
                file_name="co2_analytics_results.csv",
                mime="text/csv"
            )


# ==================================================
# 6. DATA UPLOAD
# ==================================================

elif page == "Data Upload":

    st.header("Manufacturing Data Upload")

    st.write(
        "Upload your manufacturing dataset "
        "for emissions assessment and prediction."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel file",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.lower().endswith(".csv"):

                df = pd.read_csv(uploaded_file)

            else:

                df = pd.read_excel(uploaded_file)

            # Store original uploaded dataset
            st.session_state["uploaded_df"] = df.copy()

            st.session_state["uploaded_filename"] = (
                uploaded_file.name
            )

            # Clear previous processing results
            st.session_state.pop("cleaned_df", None)
            st.session_state.pop("cleaning_summary", None)
            st.session_state.pop("prediction_results", None)
            st.session_state.pop("prediction_summary", None)

            st.success("Dataset uploaded successfully!")

            # Dataset overview
            st.subheader("Dataset Overview")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Rows",
                f"{len(df):,}"
            )

            col2.metric(
                "Total Columns",
                len(df.columns)
            )

            col3.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )

            col4.metric(
                "Duplicate Rows",
                int(df.duplicated().sum())
            )

            st.divider()

            # Data quality assessment
            st.subheader("Data Quality Assessment")

            report = assess_data_quality(df)

            quality_col1, quality_col2 = st.columns(2)

            with quality_col1:

                st.write("Missing Values by Column")

                if report["missing_values"]:

                    missing_df = pd.DataFrame(
                        list(
                            report["missing_values"].items()
                        ),
                        columns=[
                            "Column",
                            "Missing Count"
                        ]
                    )

                    st.dataframe(
                        missing_df,
                        use_container_width=True
                    )

                else:

                    st.success("No missing values detected.")

            with quality_col2:

                st.write("Negative Values by Column")

                if report["negative_values"]:

                    negative_df = pd.DataFrame(
                        list(
                            report["negative_values"].items()
                        ),
                        columns=[
                            "Column",
                            "Negative Count"
                        ]
                    )

                    st.dataframe(
                        negative_df,
                        use_container_width=True
                    )

                else:

                    st.success("No negative values detected.")

            st.divider()

            # Dataset preview
            st.subheader("Dataset Preview")

            st.dataframe(
                df.head(20),
                use_container_width=True
            )

            # Column information
            with st.expander("View Column Information"):

                column_info = pd.DataFrame({
                    "Column": df.columns,
                    "Data Type": df.dtypes.astype(str).values,
                    "Missing Values": df.isnull().sum().values,
                    "Unique Values": df.nunique().values
                })

                st.dataframe(
                    column_info,
                    use_container_width=True
                )

        except Exception as e:

            st.error(
                f"Unable to process uploaded file: {str(e)}"
            )


# ==================================================
# 7. DATA CLEANING
# ==================================================

elif page == "Data Cleaning":

    st.header("Data Cleaning & Preprocessing")

    st.write(
        "Review and clean your uploaded manufacturing dataset."
    )

    if "uploaded_df" not in st.session_state:

        st.warning("Please upload a dataset first.")

    else:

        original_df = st.session_state["uploaded_df"]

        st.subheader("Original Dataset")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Original Rows",
            f"{len(original_df):,}"
        )

        col2.metric(
            "Original Columns",
            len(original_df.columns)
        )

        col3.metric(
            "Missing Values",
            int(original_df.isnull().sum().sum())
        )

        st.divider()

        st.subheader("Cleaning Operations")

        st.markdown("""
        - Remove exact duplicate records.
        - Convert numerical columns.
        - Identify negative values for review.
        - Parse dates and remove invalid or missing dates.
        - Impute missing numerical values.
        - Impute missing categorical values.
        """)

        st.warning(
            "The target emissions column must retain its original "
            "missing values for prediction. The cleaning service "
            "must exclude it from imputation."
        )

        if st.button(
            "Start Data Cleaning",
            type="primary"
        ):

            with st.spinner("Cleaning dataset..."):

                try:

                    cleaned_df, summary = clean_dataset(
                        original_df.copy()
                    )

                    st.session_state["cleaned_df"] = cleaned_df

                    st.session_state["cleaning_summary"] = summary

                    # Clear old predictions after new cleaning
                    st.session_state.pop(
                        "prediction_results",
                        None
                    )

                    st.session_state.pop(
                        "prediction_summary",
                        None
                    )

                    st.success("Data cleaning completed!")

                except Exception as e:

                    st.error(
                        f"Cleaning failed: {str(e)}"
                    )

        # Display cleaning results
        if "cleaned_df" in st.session_state:

            cleaned_df = st.session_state["cleaned_df"]

            summary = st.session_state["cleaning_summary"]

            st.divider()

            st.subheader("Cleaning Results")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Original Rows",
                summary["original_rows"]
            )

            col2.metric(
                "Cleaned Rows",
                summary["final_rows"]
            )

            col3.metric(
                "Duplicates Removed",
                summary["duplicates_removed"]
            )

            col4.metric(
                "Invalid Dates Removed",
                summary["invalid_dates_removed"]
            )

            st.subheader("Missing Values")

            col1, col2 = st.columns(2)

            col1.metric(
                "Before Cleaning",
                summary["missing_values_before"]
            )

            col2.metric(
                "After Cleaning",
                summary["missing_values_after"]
            )

            st.subheader("Negative Values Requiring Review")

            negative_values = summary[
                "negative_values_for_review"
            ]

            if negative_values:

                negative_df = pd.DataFrame(
                    list(negative_values.items()),
                    columns=[
                        "Column",
                        "Negative Count"
                    ]
                )

                st.dataframe(
                    negative_df,
                    use_container_width=True
                )

            else:

                st.success("No negative values detected.")

            st.subheader("Cleaned Dataset Preview")

            st.dataframe(
                cleaned_df.head(20),
                use_container_width=True
            )

            # Download cleaned dataset
            csv_data = cleaned_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Cleaned CSV",
                data=csv_data,
                file_name="manufacturing_co2_cleaned.csv",
                mime="text/csv"
            )


# ==================================================
# 8. EMISSIONS PREDICTION
# ==================================================

elif page == "Emissions Prediction":

    st.header("CO₂ Emissions Prediction")

    st.write(
        "Generate manufacturing emissions predictions "
        "using the trained Gradient Boosting model."
    )

    if "cleaned_df" not in st.session_state:

        st.warning("No cleaned dataset available.")

        st.info(
            "Upload your dataset and complete Data Cleaning first."
        )

    else:

        cleaned_df = st.session_state["cleaned_df"]

        st.subheader("Dataset Information")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Records",
            f"{len(cleaned_df):,}"
        )

        col2.metric(
            "Model Features",
            "28"
        )

        col3.metric(
            "Model",
            "Gradient Boosting"
        )

        st.divider()

        st.subheader("Generate Predictions")

        st.write(
            "Existing actual emissions values are preserved. "
            "The model predicts records with missing target values."
        )

        if st.button(
            "Generate CO₂ Predictions",
            type="primary"
        ):

            with st.spinner("Generating emissions predictions..."):

                try:

                    # Generate predictions
                    results = predict_emissions(
                        cleaned_df.copy()
                    )

                    # Validate output
                    required_columns = [
                        "total_emissions_kgco2e",
                        "predicted_emissions_kgco2e",
                        "final_emissions_kgco2e",
                        "emissions_source"
                    ]

                    missing_columns = [
                        column
                        for column in required_columns
                        if column not in results.columns
                    ]

                    if missing_columns:

                        raise ValueError(
                            f"Prediction service did not return "
                            f"these columns: {missing_columns}"
                        )

                    # Generate summary
                    summary = get_prediction_summary(results)

                    # Store fresh results
                    st.session_state["prediction_results"] = results

                    st.session_state["prediction_summary"] = summary

                    st.success(
                        "Emissions predictions generated successfully!"
                    )

                except Exception as e:

                    st.session_state.pop(
                        "prediction_results",
                        None
                    )

                    st.session_state.pop(
                        "prediction_summary",
                        None
                    )

                    st.error(
                        f"Prediction failed: {str(e)}"
                    )

        # --------------------------------------------------
        # DISPLAY RESULTS - INSIDE PREDICTION MODULE
        # --------------------------------------------------

        if "prediction_results" in st.session_state:

            results = st.session_state["prediction_results"]

            required_columns = [
                "total_emissions_kgco2e",
                "predicted_emissions_kgco2e",
                "final_emissions_kgco2e",
                "emissions_source"
            ]

            missing_columns = [
                column
                for column in required_columns
                if column not in results.columns
            ]

            if missing_columns:

                st.error(
                    f"Prediction results are missing columns: "
                    f"{missing_columns}. Generate predictions again."
                )

            else:

                # Calculate summary
                actual_count = int(
                    (results["emissions_source"] == "Actual").sum()
                )

                predicted_count = int(
                    (results["emissions_source"] == "Predicted").sum()
                )

                final_values = results[
                    "final_emissions_kgco2e"
                ]

                total_emissions = final_values.sum()

                average_emissions = final_values.mean()

                # Prediction summary
                st.divider()

                st.subheader("Prediction Summary")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Records",
                    f"{len(results):,}"
                )

                col2.metric(
                    "Actual Records",
                    f"{actual_count:,}"
                )

                col3.metric(
                    "Predicted Records",
                    f"{predicted_count:,}"
                )

                col4, col5 = st.columns(2)

                col4.metric(
                    "Total Final Emissions",
                    f"{total_emissions:,.2f} kgCO₂e"
                )

                col5.metric(
                    "Average Final Emissions",
                    f"{average_emissions:,.2f} kgCO₂e"
                )

                # Actual versus predicted
                st.divider()

                st.subheader("Emissions Source Breakdown")

                source_data = (
                    results["emissions_source"]
                    .value_counts()
                )

                st.bar_chart(source_data)

                # --------------------------------------------------
                # ACTUAL VS PREDICTED MODEL EVALUATION
                # --------------------------------------------------

                st.divider()

                st.subheader("Model Evaluation")

                st.write(
                    "Evaluates model predictions against records "
                    "where actual emissions measurements are available."
                )

                try:

                    actual_count = results["total_emissions_kgco2e"].notna().sum()

                    predicted_count = results["predicted_emissions_kgco2e"].notna().sum()

                    both_count = results[
    [
        "total_emissions_kgco2e",
        "predicted_emissions_kgco2e"
    ]
].dropna().shape[0]

                    st.write("### Evaluation Data Diagnostics")

                    col1, col2, col3 = st.columns(3)

                    col1.metric("Actual Values", int(actual_count))
                    col2.metric("Predicted Values", int(predicted_count))
                    col3.metric("Records Available for Evaluation", int(both_count))

                    metrics, evaluation_data = evaluate_predictions(results)



                    col1, col2, col3, col4 = st.columns(4)

                    col1.metric(
                        "MAE",
                        f"{metrics['mae']:.2f} kgCO₂e"
                    )

                    col2.metric(
                        "RMSE",
                        f"{metrics['rmse']:.2f} kgCO₂e"
                    )

                    col3.metric(
                        "R² Score",
                        f"{metrics['r2']:.4f}"
                    )

                    col4.metric(
                        "MAPE",
                        f"{metrics['mape']:.2f}%"
                    )

                    st.caption(
                        f"Evaluation based on "
                        f"{metrics['evaluation_records']:,} records "
                        f"with actual emissions measurements."
                    )

                    # Actual vs Predicted chart
                    st.subheader("Actual vs Predicted Comparison")

                    chart_data = evaluation_data[
                        [
                            "total_emissions_kgco2e",
                            "predicted_emissions_kgco2e"
                        ]
                    ].rename(
                        columns={
                            "total_emissions_kgco2e": "Actual",
                            "predicted_emissions_kgco2e": "Predicted"
                        }
                    )

                    st.scatter_chart(
                        chart_data,
                        x="Actual",
                        y="Predicted"
                    )

                    # Error analysis
                    st.subheader("Prediction Error Analysis")

                    error_col1, error_col2 = st.columns(2)

                    error_col1.metric(
                        "Average Prediction Error",
                        f"{evaluation_data['prediction_error'].mean():.2f} kgCO₂e"
                    )

                    error_col2.metric(
                        "Maximum Absolute Error",
                        f"{evaluation_data['absolute_error'].max():.2f} kgCO₂e"
                    )

                    st.subheader("Detailed Evaluation Records")

                    st.dataframe(
                        evaluation_data,
                        use_container_width=True
                    )

                except ValueError as e:

                    st.info(
                        f"Model evaluation is not available: {str(e)}"
                    )


                # Completed dataset
                st.divider()

                st.subheader("Completed Emissions Dataset")

                st.dataframe(
                    results.head(50),
                    use_container_width=True
                )

                # Download completed dataset
                csv_data = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Completed Emissions Dataset",
                    data=csv_data,
                    file_name="completed_emissions_dataset.csv",
                    mime="text/csv"
                )


# ==================================================
# 9. AI ASSISTANT
# ==================================================


elif page == "AI Assistant":

    st.header("CO2 Intelligence Assistant")

    st.caption(
        "Ask questions about emissions in your currently uploaded dataset."
    )

    # Initialize chat history for this session
    if "analysis_chat_history" not in st.session_state:
        st.session_state.analysis_chat_history = []

    # Initialize the analysis agent once per session
    if "data_analysis_agent" not in st.session_state:
        st.session_state.data_analysis_agent = DataAnalysisAgent()

    def display_analysis_result(result):

        if result["summary"] is not None:
            st.subheader("Overall Emissions Summary")
            st.json(result["summary"])

        if result["data"] is not None:
            st.subheader("Analysis Results")
            st.dataframe(
                result["data"],
                use_container_width=True
            )

        if result["figure"] is not None:
            st.subheader("Visualization")
            st.plotly_chart(
                result["figure"],
                use_container_width=True
            )

    # Display previous conversation
    for message in st.session_state.analysis_chat_history:

        with st.chat_message(message["role"]):

            if message["role"] == "user":
                st.markdown(message["content"])

            else:
                if message.get("error"):
                    st.error(message["error"])

                if message.get("result"):
                    display_analysis_result(message["result"])

    # Chat input
    user_question = st.chat_input(
        "Ask something about your emissions data..."
    )

    if user_question:

        # Display and save the user's question
        st.session_state.analysis_chat_history.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):

            # Use only the current session's prediction results
            current_data = st.session_state.get("prediction_results")

            if current_data is None or current_data.empty:

                error_message = (
                    "Please upload a dataset, clean it, and run "
                    "emissions prediction before asking analytical questions."
                )

                st.warning(error_message)

                st.session_state.analysis_chat_history.append({
                    "role": "assistant",
                    "error": error_message
                })

            else:

                try:
                    with st.spinner("Analyzing your emissions data..."):

                        result = st.session_state.data_analysis_agent.analyze(
                            current_data.copy(),
                            user_question
                        )

                    display_analysis_result(result)

                    st.session_state.analysis_chat_history.append({
                        "role": "assistant",
                        "result": result
                    })

                except Exception as e:

                    error_message = f"Unable to complete analysis: {str(e)}"

                    st.error(error_message)

                    st.session_state.analysis_chat_history.append({
                        "role": "assistant",
                        "error": error_message
                    })

