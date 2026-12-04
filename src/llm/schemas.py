
from pydantic import BaseModel, Field
from typing import Optional, List, Literal


class UserIntent(BaseModel):

    intent: Literal[
        "emissions_prediction",
        "emissions_calculation",
        "document_question",
        "general_question"
    ]

    plant: Optional[str] = None

    period: Optional[str] = None

    missing_information: List[str] = Field(
        default_factory=list
    )

from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, List, Literal


class PredictionInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    # Numerical features

    production_volume_units: float = Field(ge=0, allow_inf_nan=False)
    rated_capacity_units: float = Field(gt=0, allow_inf_nan=False)
    machine_utilization_pct: float = Field(ge=0, le=100, allow_inf_nan=False)

    electricity_consumption_kwh: float = Field(ge=0, allow_inf_nan=False)
    renewable_electricity_share_pct: float = Field(ge=0, le=100, allow_inf_nan=False)
    grid_emission_factor_kgco2e_per_kwh: float = Field(ge=0, allow_inf_nan=False)

    natural_gas_consumption_m3: float = Field(ge=0, allow_inf_nan=False)
    diesel_consumption_litres: float = Field(ge=0, allow_inf_nan=False)
    lpg_consumption_kg: float = Field(ge=0, allow_inf_nan=False)
    biomass_consumption_kg: float = Field(ge=0, allow_inf_nan=False)

    refrigerant_leakage_kg: float = Field(ge=0, allow_inf_nan=False)
    refrigerant_gwp: float = Field(ge=0, allow_inf_nan=False)

    water_consumption_m3: float = Field(ge=0, allow_inf_nan=False)
    waste_generated_kg: float = Field(ge=0, allow_inf_nan=False)
    waste_recycled_pct: float = Field(ge=0, le=100, allow_inf_nan=False)

    raw_material_input_tonnes: float = Field(ge=0, allow_inf_nan=False)
    inbound_freight_tonne_km: float = Field(ge=0, allow_inf_nan=False)
    outbound_freight_tonne_km: float = Field(ge=0, allow_inf_nan=False)

    employee_commute_km_total: float = Field(ge=0, allow_inf_nan=False)
    employee_count: float = Field(ge=0, allow_inf_nan=False)
    business_travel_km: float = Field(ge=0, allow_inf_nan=False)

    # Categorical features

    plant: str
    department: str
    production_line: str
    product_type: str
    shift: str
    primary_fuel: str
    main_raw_material: str


from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, Literal



class DataAnalysisRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    analysis_type: Literal[
        "grouped_emissions",
        "top_emitters",
        "monthly_trend",
        "overall_summary"
    ]

    group_by: Optional[Literal[
        "plant",
        "department",
        "production_line",
        "product_type",
        "shift",
        "primary_fuel",
        "main_raw_material"
    ]] = None

    metric: Literal[
        "total_emissions",
        "average_emissions"
    ] = "total_emissions"

    chart_type: Literal[
        "bar",
        "line",
        "pie",
        "none"
    ] = "none"

    plant: Optional[str] = None

    top_n: Optional[int] = Field(
        default=5,
        ge=1,
        le=20
    )

    period: Optional[str] = None
