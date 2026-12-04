
from src.llm.schemas import PredictionInput
from pydantic import ValidationError


def main():

    prediction_data = {

        "production_volume_units": 5000,
        "rated_capacity_units": 7000,
        "machine_utilization_pct": 85,

        "electricity_consumption_kwh": 12000,
        "renewable_electricity_share_pct": 30,
        "grid_emission_factor_kgco2e_per_kwh": 0.72,

        "natural_gas_consumption_m3": 500,
        "diesel_consumption_litres": 100,
        "lpg_consumption_kg": 50,
        "biomass_consumption_kg": 200,

        "refrigerant_leakage_kg": 0.5,
        "refrigerant_gwp": 1430,

        "water_consumption_m3": 300,
        "waste_generated_kg": 1000,
        "waste_recycled_pct": 60,

        "raw_material_input_tonnes": 20,
        "inbound_freight_tonne_km": 1500,
        "outbound_freight_tonne_km": 1200,

        "employee_commute_km_total": 5000,
        "employee_count": 150,
        "business_travel_km": 2000,

        "plant": "Plant A",
        "department": "Manufacturing",
        "production_line": "Line 1",
        "product_type": "Product A",
        "shift": "Day",
        "primary_fuel": "Natural Gas",
        "main_raw_material": "Steel"
    }

    try:

        validated_data = PredictionInput.model_validate(
            prediction_data
        )

        print("PREDICTION INPUT VALIDATED")

        print("\nTotal features:", len(validated_data.model_dump()))

        print("\nValidated data:")
        print(validated_data.model_dump())

    except ValidationError as error:

        print("VALIDATION FAILED")
        print(error)


if __name__ == "__main__":
    main()
