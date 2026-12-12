from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

PLANT_FILE = (
    BASE_DIR / "data" / "preprocessed"
    / "co2_plant_processed.csv"
)

FINANCE_DATA_FILE = (
    BASE_DIR / "data" / "preprocessed"
    / "co2_finance_processed.csv"
)

MODULE7_FILE = (
    BASE_DIR / "outputs" / "module7"
    / "financial_valuation.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "module8"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_FILE = OUTPUT_DIR / "future_summary.csv"
PROJECTION_FILE = OUTPUT_DIR / "daily_projection.csv"
MACHINE_FILE = OUTPUT_DIR / "machine_impact.csv"

HOURS_PER_DAY = 24
DAYS_PER_MONTH = 30
DAYS_PER_YEAR = 365

def find_column(df, candidates, required=True):

    for column in candidates:
        if column in df.columns:
            return column

    if required:
        raise ValueError(
            f"Required column not found.\n"
            f"Expected one of: {candidates}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    return None


def get_machine_column(df):

    return find_column(
        df,
        [
            "machine_id",
            "Machine_ID",
           
        ]
    )


def get_datetime_column(df):

    return find_column(
        df,
        [
            "timestamp",
            "Timestamp",
            
        ],
        required=False
    )


def normalize_machine_ids(df):
    df = df.copy()
    machine_col = get_machine_column(df)
    df["_machine_key"] = (
        df[machine_col]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df.loc[
        df["_machine_key"].isin(["", "NAN", "NONE"]),
        "_machine_key"
    ] = np.nan

    return df



def load_data():

    for file_path in [
        PLANT_FILE,
        FINANCE_DATA_FILE,
        MODULE7_FILE
    ]:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    plant = pd.read_csv(PLANT_FILE)
    finance = pd.read_csv(FINANCE_DATA_FILE)
    module7 = pd.read_csv(MODULE7_FILE)

    print("Plant data:", plant.shape)
    print("Finance data:", finance.shape)
    print("Module 7 data:", module7.shape)

    return plant, finance, module7

def calculate_revenue(plant):

    plant = normalize_machine_ids(plant)

    price_col = find_column(
        plant,
        ["Selling_Price_Per_Unit_INR"]
    )

    units_col = find_column(
        plant,
        ["units_produced"]
    )

    plant[price_col] = pd.to_numeric(
        plant[price_col],
        errors="coerce"
    )

    plant[units_col] = pd.to_numeric(
        plant[units_col],
        errors="coerce"
    )

    plant = plant.dropna(
        subset=[price_col, units_col, "_machine_key"]
    )

    plant["revenue_inr"] = (
        plant[price_col] * plant[units_col]
    )

    revenue_by_machine = (
        plant.groupby("_machine_key")
        .agg(
            total_units_produced=(units_col, "sum"),
            total_revenue_inr=("revenue_inr", "sum")
        )
        .reset_index()
    )

    total_revenue = plant["revenue_inr"].sum()

    return plant, revenue_by_machine, total_revenue



def calculate_expenses(finance, revenue_by_machine):

    finance = normalize_machine_ids(finance)

    expense_columns = [
        "Variable_Op_Cost_INR",
        "Amortized_Maintenance_Cost_INR",
        "Raw_Material_Cost_INR",
        "Plant_Overhead_Allocation_INR"
    ]

    for column in expense_columns:

        if column not in finance.columns:
            raise ValueError(
                f"Missing expense column: {column}"
            )

        finance[column] = pd.to_numeric(
            finance[column],
            errors="coerce"
        )

    finance = finance.dropna(
        subset=["_machine_key"]
    )

    finance["record_expense_inr"] = (
        finance[expense_columns]
        .fillna(0)
        .sum(axis=1)
    )

    finance_agg = (
        finance.groupby("_machine_key")
        ["record_expense_inr"]
        .sum()
        .reset_index()
        .rename(
            columns={
                "record_expense_inr":
                    "total_expense_inr"
            }
        )
    )

    plant_machines = set(
        revenue_by_machine["_machine_key"]
    )

    finance_machines = set(
        finance_agg["_machine_key"]
    )

    unmatched = plant_machines - finance_machines

    if unmatched:
        raise ValueError(
            "Plant machines missing from finance data: "
            + ", ".join(sorted(unmatched))
        )

    merged = revenue_by_machine.merge(
        finance_agg,
        on="_machine_key",
        how="inner",
        validate="one_to_one"
    )

    if merged.empty:
        raise ValueError(
            "No matching machines between plant "
            "and finance datasets."
        )

    merged["baseline_profit_inr"] = (
        merged["total_revenue_inr"]
        - merged["total_expense_inr"]
    )

    total_revenue = merged["total_revenue_inr"].sum()
    total_expenses = merged["total_expense_inr"].sum()
    total_profit = total_revenue - total_expenses

    print("\n========== PROFIT AUDIT ==========")
    print(f"Revenue:  ₹{total_revenue:,.2f}")
    print(f"Expenses: ₹{total_expenses:,.2f}")
    print(f"Profit:   ₹{total_profit:,.2f}")

    print("\nExpense totals by component:")

    print(
        finance[expense_columns]
        .sum()
        .to_string()
    )

    print("\nMachine-wise financial summary:")

    print(
        merged[
            [
                "_machine_key",
                "total_revenue_inr",
                "total_expense_inr",
                "baseline_profit_inr"
            ]
        ].to_string(index=False)
    )

    return merged, total_expenses, total_profit

def get_current_hour_impact(module7):

    module7 = normalize_machine_ids(module7)

    impact_col = find_column(
        module7,
        [
            "estimated_total_financial_impact_inr",
            "total_financial_impact_inr",
            "financial_impact_inr",
            "total_impact_inr"
        ]
    )

    module7["financial_impact_inr"] = pd.to_numeric(
        module7[impact_col],
        errors="coerce"
    )

    module7 = module7.dropna(
        subset=["financial_impact_inr"]
    )

    if module7.empty:
        raise ValueError(
            "Module 7 contains no valid financial impact values."
        )

    datetime_col = get_datetime_column(module7)

    if datetime_col:

        module7["_datetime"] = pd.to_datetime(
            module7[datetime_col],
            errors="coerce"
        )

        module7 = module7.dropna(
            subset=["_datetime"]
        )

        if module7.empty:
            raise ValueError(
                "Module 7 timestamps could not be parsed."
            )

        module7["_hour"] = (
            module7["_datetime"].dt.floor("h")
        )

        latest_hour = module7["_hour"].max()

        current_hour_data = module7[
            module7["_hour"] == latest_hour
        ].copy()

        print("Latest Module 7 hour:", latest_hour)

    else:

        current_hour_data = module7.copy()

        print(
            "Warning: Module 7 has no recognized timestamp. "
            "Using all available impact rows as the hourly estimate."
        )

    current_hour_loss = (
        current_hour_data["financial_impact_inr"].sum()
    )

    machine_impact = (
        current_hour_data.groupby("_machine_key")
        ["financial_impact_inr"]
        .sum()
        .reset_index()
        .sort_values(
            "financial_impact_inr",
            ascending=False
        )
    )

    return current_hour_loss, machine_impact


def run_module8():

    print("\n========== MODULE 8 ==========")

    plant, finance, module7 = load_data()

    plant, revenue_by_machine, total_revenue = (
        calculate_revenue(plant)
    )

    profit_data, total_expenses, total_profit = (
        calculate_expenses(
            finance,
            revenue_by_machine
        )
    )

    current_hour_loss, machine_impact = (
        get_current_hour_impact(module7)
    )

    daily_impact = current_hour_loss * HOURS_PER_DAY

    monthly_impact = (
        daily_impact * DAYS_PER_MONTH
    )

    annual_impact = (
        daily_impact * DAYS_PER_YEAR
    )

    profit_after_impact = (
        total_profit - current_hour_loss
    )

    summary = pd.DataFrame([{

        "current_hour_loss_inr":
            current_hour_loss,

        "daily_financial_impact_inr":
            daily_impact,

        "monthly_financial_impact_inr":
            monthly_impact,

        "annual_financial_impact_inr":
            annual_impact,

        "total_current_revenue_inr":
            total_revenue,

        "total_current_expenses_inr":
            total_expenses,

        "total_current_profit_inr":
            total_profit,

        "profit_after_impact_inr":
            profit_after_impact

    }])

    summary.to_csv(
        SUMMARY_FILE,
        index=False
    )

    projection = pd.DataFrame({

        "period": [
            "Current Hour",
            "1 Day",
            "1 Month",
            "1 Year"
        ],

        "financial_impact_inr": [
            current_hour_loss,
            daily_impact,
            monthly_impact,
            annual_impact
        ]

    })

    projection.to_csv(
        PROJECTION_FILE,
        index=False
    )

    machine_impact.to_csv(
        MACHINE_FILE,
        index=False
    )

    print("\n========== RESULTS ==========")
    print(f"Current Hour Loss: ₹{current_hour_loss:,.2f}")
    print(f"Daily Impact: ₹{daily_impact:,.2f}")
    print(f"Monthly Impact: ₹{monthly_impact:,.2f}")
    print(f"Annual Impact: ₹{annual_impact:,.2f}")
    print(f"Total Revenue: ₹{total_revenue:,.2f}")
    print(f"Total Expenses: ₹{total_expenses:,.2f}")
    print(f"Total Profit: ₹{total_profit:,.2f}")
    print(f"Profit After Impact: ₹{profit_after_impact:,.2f}")

    return {
        "summary": summary,
        "projection": projection,
        "machine_impact": machine_impact
    }


if __name__ == "__main__":
    run_module8()
