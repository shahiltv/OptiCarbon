from pathlib import Path
import pandas as pd
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "preprocessed"
    / "co2_plant_processed.csv"
)

FALLBACK_DATA_PATH = BASE_DIR / "co2_plant_processed(1).csv"

REQUIRED_COLUMNS = [
    "timestamp",
    "machine_id",
    "machine_type",
]

ENERGY_COLUMN = "total_energy_kwh_eq"

CO2_COLUMN = "co2_emission_kg"

def get_dataset_path():
    if DATA_PATH.exists():
        return DATA_PATH
    if FALLBACK_DATA_PATH.exists():
        return FALLBACK_DATA_PATH

    return None


def load_historical_data():
    path = get_dataset_path()

    if path is None:
        return None, None

    try:
        df = pd.read_csv(path, low_memory=False)

        missing = [
            column
            for column in REQUIRED_COLUMNS
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                "Dataset is missing required columns: "
                + ", ".join(missing)
            )

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            errors="coerce",
        )

        df = (
            df.dropna(subset=["timestamp"])
            .sort_values("timestamp")
            .copy()
        )

        return df, None

    except Exception as exc:
        return None, str(exc)




def numeric_sum(df, column):
    if not column or column not in df.columns:
        return None
    return pd.to_numeric(
        df[column],
        errors="coerce",
    ).sum(min_count=1)


def numeric_mean(df, column):
    if not column or column not in df.columns:
        return None

    return pd.to_numeric(
        df[column],
        errors="coerce",
    ).mean()


def fmt_number(value, decimals=0):

    if value is None or pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}"


def format_percentage(value):

    if value is None or pd.isna(value):
        return "N/A"

    return f"{value:,.2f}%"


def safe_int(value, default=0):
    if pd.isna(value):
        return default
    return int(value)


def build_dashboard_data(df):
 
   

    co2_col = CO2_COLUMN
    total_co2 = (
        numeric_sum(df, co2_col)
        if co2_col
        else None
    )

    total_energy = numeric_sum(df, ENERGY_COLUMN)

    avg_efficiency = numeric_mean(
        df,
        "efficiency_percent",
    )

    total_revenue = numeric_sum(df, "revenue")
    total_expense = numeric_sum(df, "expense")
    total_profit = total_revenue - total_expense 
  
    latest = (
        df.sort_values("timestamp", ascending=False)
        .head(12)
        .copy()
    )

    display_cols = [
        column
        for column in [
            "timestamp",
            "machine_id",
            "machine_type",
            ENERGY_COLUMN,
            co2_col,
            "efficiency_percent",
            "units_produced",
            "revenue",
            "profit",
        ]
        if column and column in latest.columns
    ]

    if not latest.empty:
        latest["timestamp"] = latest["timestamp"].dt.strftime(
            "%Y-%m-%d %H:%M"
        )

    latest_rows = (
        latest[display_cols]
        .where(pd.notna(latest[display_cols]), None)
        .to_dict("records")
    )

#energy co2 trend 
    trend = df.copy()
    trend["timestamp"] = pd.to_datetime(
    trend["timestamp"],
    errors="coerce",)


    trend["date"] = trend["timestamp"].dt.floor("D")

    daily = trend.groupby("date").agg(
    energy=(
        ENERGY_COLUMN,
        lambda values: pd.to_numeric(
            values, errors="coerce"
        ).sum(min_count=1),
    ),
    co2=(
        CO2_COLUMN,
        lambda values: pd.to_numeric(
            values, errors="coerce"
        ).sum(min_count=1),
    ),)

    daily = daily.sort_index().tail(14)

    trend_dates = daily.index

    energy_trend = daily["energy"]
    co2_trend = daily["co2"]

    machine_summary = []

    if "machine_id" in df.columns:
        grouped = df.groupby(
            ["machine_id", "machine_type"],
            dropna=False,
        )

        for (machine_id, machine_type), group in grouped:
            machine_summary.append(
                {
                    "machine_id": str(machine_id),
                    "machine_type": str(machine_type),
                    "energy": safe_int(
                        numeric_sum(group, ENERGY_COLUMN)
                    ),
                    "co2": (
                        safe_int(numeric_sum(group, co2_col))
                        if co2_col
                        else None
                    ),
                    "efficiency": safe_int(
                        numeric_mean(
                            group,
                            "efficiency_percent",
                        )
                    ),
                    "revenue": safe_int(
                        numeric_sum(group, "revenue")
                    ),
                    "profit": safe_int(
                        numeric_sum(group, "profit")
                    ),
                    "records": int(len(group)),
                }
            )
    machine_summary.sort(
        key=lambda item: (
            item["co2"] is not None
            and not pd.isna(item["co2"]),
            (
                item["co2"]
                if item["co2"] is not None
                and not pd.isna(item["co2"])
                else 0
            ),
        ),
        reverse=True,
    )

    dataset_path = get_dataset_path()

    start_date = (
        df["timestamp"].min().strftime("%d %b %Y")
        if not df.empty
        else "N/A"
    )

    end_date = (
        df["timestamp"].max().strftime("%d %b %Y")
        if not df.empty
        else "N/A"
    )

  
    return {
        "dataset_name": (
            dataset_path.name
            if dataset_path
            else "Dataset"
        ),

        "record_count": len(df),

        "machine_count": int(
            df["machine_id"].nunique()
        ),

        "start_date": start_date,
        "end_date": end_date,

        "total_co2": fmt_number(total_co2),
        "total_energy": fmt_number(total_energy),

        "avg_efficiency": format_percentage(
            avg_efficiency
        ),

        "total_revenue": fmt_number(total_revenue),
        "total_expense": fmt_number(total_expense),
        "total_profit": fmt_number(total_profit),

        "latest_rows": latest_rows,
        "table_columns": display_cols,

        "co2_column": co2_col or "CO₂",

        "trend_labels": [
            date.strftime("%d %b")
            for date in trend_dates
        ],

        "energy_trend": [
            round(float(value), 2)
            if pd.notna(value)
            else None
            for value in energy_trend.values
        ],

        "co2_trend": [
            round(float(value), 2)
            if pd.notna(value)
            else None
            for value in co2_trend.values
        ],

        "machines": [
            {
                **machine,
                "energy_fmt": fmt_number(
                    machine["energy"]
                ),
                "co2_fmt": fmt_number(
                    machine["co2"]
                ),
                "efficiency_fmt": format_percentage(
                    machine["efficiency"]
                ),
                "revenue_fmt": fmt_number(
                    machine["revenue"]
                ),
                "profit_fmt": fmt_number(
                    machine["profit"]
                ),
            }
            for machine in machine_summary
        ],

        "has_revenue": "revenue" in df.columns,

        "has_profit": (
            "profit" in df.columns
            or (
                "revenue" in df.columns
                and "expense" in df.columns
            )
        ),
    }
