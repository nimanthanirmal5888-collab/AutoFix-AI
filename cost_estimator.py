from pathlib import Path
import pandas as pd


DATASET_PATH = (
    Path(__file__).resolve().parent
    / "dataset"
    / "repair_costs.csv"
)


def normalize(value):
    if pd.isna(value):
        return ""
    return str(value).strip().casefold()


def estimate_repair_cost(repair_type, make, model, transmission_type=None):
    """
    Return mean parts, labour and total costs for a matching repair.

    When transmission_type is supplied, prefer exact Manual/Automatic rows.
    If no exact rows exist, fall back to legacy rows marked Not specified.
    All CSV prices are synthetic demonstration estimates, not quotations.
    """
    if not DATASET_PATH.exists():
        print("Repair cost dataset not found:", DATASET_PATH)
        return None

    df = pd.read_csv(DATASET_PATH)
    required_columns = [
        "repair_type", "vehicle_make", "vehicle_model",
        "parts_cost_lkr", "labor_cost_lkr"
    ]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in repair_costs.csv: {missing}")

    for column in ["repair_type", "vehicle_make", "vehicle_model"]:
        df[column] = df[column].apply(normalize)

    df["parts_cost_lkr"] = pd.to_numeric(df["parts_cost_lkr"], errors="coerce")
    df["labor_cost_lkr"] = pd.to_numeric(df["labor_cost_lkr"], errors="coerce")

    matching = df[
        (df["repair_type"] == normalize(repair_type))
        & (df["vehicle_make"] == normalize(make))
        & (df["vehicle_model"] == normalize(model))
    ].dropna(subset=["parts_cost_lkr", "labor_cost_lkr"])

    requested_transmission = normalize(transmission_type)
    if requested_transmission and "transmission_type" in df.columns:
        if requested_transmission in {"manual", "automatic"}:
            exact = matching[
                matching["transmission_type"].apply(normalize) == requested_transmission
            ]
            legacy = matching[
                matching["transmission_type"].apply(normalize).isin({"", "not specified"})
            ]
            matching = exact if not exact.empty else legacy

    if matching.empty:
        return None

    parts_cost = float(matching["parts_cost_lkr"].mean())
    labor_cost = float(matching["labor_cost_lkr"].mean())
    return {
        "parts_cost": parts_cost,
        "labor_cost": labor_cost,
        "total_cost": parts_cost + labor_cost,
    }
