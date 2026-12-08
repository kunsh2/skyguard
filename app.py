
from flask import Flask, render_template, request, jsonify, send_from_directory, abort
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

SENSOR_COLUMNS = [
    "Temperature (C)",
    "Pressure (millibars)",
    "Humidity"
]

DATE_COLUMNS = [
    "Formatted Date",
    "Formatted_Date",
    "Date",
    "timestamp",
    "Timestamp"
]

ALGORITHMS = {
    "Isolation_Forest": [
        "isolationforest",
        "isolation",
        "iforest"
    ],
    "LOF": [
        "localoutlierfactor",
        "lof"
    ]
}

OUTPUT_IMAGES = {
    "sensor_boxplots.png",
    "sensor_correlation.png",
    "sensor_distributions.png",
    "SkyGuard_Confusion_Matrices.png",
    "SkyGuard_Model_Comparison.png"
}


# ============================================================
# 2. CSV LOADING
# ============================================================

def load_csv(folder, filename):

    path = folder / filename

    if not path.is_file():
        print(f"[SkyGuard] File not found: {path}")
        return pd.DataFrame()

    try:
        df = pd.read_csv(path, low_memory=False)

        print(f"[SkyGuard] Loaded {filename}: {df.shape}")

        return df

    except Exception as error:
        print(f"[SkyGuard] Error loading {filename}: {error}")
        return pd.DataFrame()


def load_first_available(folder, filenames):

    for filename in filenames:

        df = load_csv(folder, filename)

        if not df.empty:
            return df

    return pd.DataFrame()


def load_project_datasets():

    return {

        "raw_test": load_csv(
            DATA_DIR,
            "weather_test.csv"
        ),

        "raw_train": load_csv(
            DATA_DIR,
            "weather_train.csv"
        ),

        "clean_test": load_csv(
            OUTPUT_DIR,
            "weather_test_clean.csv"
        ),

        "clean_train": load_csv(
            OUTPUT_DIR,
            "weather_train_clean.csv"
        ),

        "anomaly_results": load_csv(
            OUTPUT_DIR,
            "SkyGuard_Anomaly_Results.csv"
        ),

        "final_results": load_first_available(
            OUTPUT_DIR,
            [
                "SkyGuard_Final_Results.csv",
                "SkyGuard_Final_Evaluation.csv"
            ]
        ),

        "evaluation": load_first_available(
            OUTPUT_DIR,
            [
                "SkyGuard_Model_Evaluation.csv",
                "SkyGuard_Final_Evaluation.csv"
            ]
        ),

        "comparison": load_first_available(
            OUTPUT_DIR,
            [
                "SkyGuard_Model_Comparison.csv",
                "SkyGuard_Model_Comparison_Results.csv"
            ]
        )
    }


# ============================================================
# 3. DATE HELPERS
# ============================================================

def find_date_column(df):

    if df.empty:
        return None

    for column in DATE_COLUMNS:

        if column in df.columns:
            return column

    for column in df.columns:

        name = str(column).lower()

        if "date" in name or "timestamp" in name:
            return column

    return None


def parse_dates(df):

    date_column = find_date_column(df)

    if date_column is None or df.empty:

        return (
            None,
            pd.Series(dtype="datetime64[ns, UTC]")
        )

    dates = pd.to_datetime(
        df[date_column],
        errors="coerce",
        utc=True
    )

    return date_column, dates


def get_date_information(df):

    if df.empty:
        return None, None, None

    date_column, dates = parse_dates(df)

    valid_dates = dates.dropna()

    if valid_dates.empty:

        return date_column, None, None

    return (
        date_column,
        valid_dates.min().strftime("%Y-%m-%d"),
        valid_dates.max().strftime("%Y-%m-%d")
    )


# ============================================================
# 4. SENSOR DATA PREPARATION
# ============================================================

def prepare_sensor_data(df):

    if df.empty:
        return pd.DataFrame()

    date_column = find_date_column(df)

    available_sensors = [
        column
        for column in SENSOR_COLUMNS
        if column in df.columns
    ]

    if not available_sensors:
        return pd.DataFrame()

    columns = (
        [date_column] if date_column else []
    ) + available_sensors

    result = df[columns].copy()

    for column in available_sensors:

        result[column] = pd.to_numeric(
            result[column],
            errors="coerce"
        )

    return result


def get_original_sensor_data(datasets):

    # Prefer original, unscaled test data.
    for key in [
        "raw_test",
        "clean_test",
        "raw_train",
        "clean_train"
    ]:

        source = datasets.get(
            key,
            pd.DataFrame()
        )

        if source.empty:
            continue

        prepared = prepare_sensor_data(source)

        if all(
            column in prepared.columns
            for column in SENSOR_COLUMNS
        ):

            return prepared.reset_index(drop=True)

    return pd.DataFrame()


# ============================================================
# 5. SENSOR STATISTICS
# ============================================================

def get_sensor_stats(df):

    stats = {}

    for column in SENSOR_COLUMNS:

        if column not in df.columns:
            continue

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        if values.empty:
            continue

        stats[column] = {

            "mean": round(
                float(values.mean()), 2
            ),

            "min": round(
                float(values.min()), 2
            ),

            "max": round(
                float(values.max()), 2
            ),

            "count": int(
                values.count()
            )
        }

    return stats


# ============================================================
# 6. DATE FILTERING
# ============================================================

def filter_sensor_data(
    df,
    start_date=None,
    end_date=None
):

    if df.empty:
        return df.copy()

    date_column = find_date_column(df)

    if not date_column:
        return df.copy()

    result = df.copy()

    result["_parsed_date"] = pd.to_datetime(
        result[date_column],
        errors="coerce",
        utc=True
    )

    result = result.dropna(
        subset=["_parsed_date"]
    )

    if start_date:

        start = pd.to_datetime(
            start_date,
            errors="coerce",
            utc=True
        )

        if pd.notna(start):

            result = result[
                result["_parsed_date"] >= start
            ]

    if end_date:

        end = pd.to_datetime(
            end_date,
            errors="coerce",
            utc=True
        )

        if pd.notna(end):

            # Include the complete selected end date.
            end = end + pd.Timedelta(days=1)

            result = result[
                result["_parsed_date"] < end
            ]

    return result


# ============================================================
# 7. ANOMALY DETECTION HELPERS
# ============================================================

def normalize_column_name(name):

    return (
        str(name)
        .lower()
        .replace("_", "")
        .replace(" ", "")
        .replace("-", "")
        .replace(".", "")
    )


def find_prediction_column(df, algorithm):

    if df.empty:
        return None

    aliases = ALGORITHMS.get(
        algorithm,
        [normalize_column_name(algorithm)]
    )

    for keyword in [
        "status",
        "prediction",
        "predict",
        "label"
    ]:

        for column in df.columns:

            normalized = normalize_column_name(
                column
            )

            if (
                any(alias in normalized for alias in aliases)
                and keyword in normalized
            ):

                return column

    for column in df.columns:

        normalized = normalize_column_name(
            column
        )

        if normalized in aliases:
            return column

    return None


def get_anomaly_mask(df, algorithm):

    if df.empty:

        return pd.Series(
            False,
            index=df.index,
            dtype=bool
        )

    column = find_prediction_column(
        df,
        algorithm
    )

    if column is None:

        print(
            f"[SkyGuard] No prediction column found for {algorithm}"
        )

        return pd.Series(
            False,
            index=df.index,
            dtype=bool
        )

    values = df[column]

    text_values = (
        values.astype(str)
        .str.strip()
        .str.lower()
    )

    numeric_values = pd.to_numeric(
        values,
        errors="coerce"
    )

    if "status" in normalize_column_name(column):

        return text_values.isin([
            "anomaly",
            "outlier",
            "fault",
            "-1"
        ])

    # Isolation Forest / LOF convention:
    # -1 = anomaly, 1 = normal.
    if numeric_values.notna().any():

        return numeric_values == -1

    return text_values.isin([
        "anomaly",
        "outlier",
        "fault",
        "-1"
    ])


def get_results_dataframe(datasets):

    anomaly_results = datasets.get(
        "anomaly_results",
        pd.DataFrame()
    )

    if not anomaly_results.empty:
        return anomaly_results

    return datasets.get(
        "final_results",
        pd.DataFrame()
    )


def get_anomaly_summary(results, algorithm="Isolation_Forest"):

    if results.empty:

        return {
            "evaluated_count": 0,
            "anomaly_count": 0,
            "normal_readings": 0,
            "anomaly_percentage": 0.0
        }

    mask = get_anomaly_mask(
        results,
        algorithm
    )

    evaluated_count = len(results)

    anomaly_count = int(mask.sum())

    normal_readings = (
        evaluated_count - anomaly_count
    )

    percentage = (
        anomaly_count / evaluated_count * 100
        if evaluated_count > 0
        else 0
    )

    return {

        "evaluated_count": evaluated_count,

        "anomaly_count": anomaly_count,

        "normal_readings": normal_readings,

        "anomaly_percentage": round(
            percentage,
            2
        )
    }


# ============================================================
# 8. SAFE DATAFRAME CONVERSION
# ============================================================

def dataframe_to_records(df, limit=200):

    if df.empty:
        return []

    safe_df = (
        df.head(limit)
        .copy()
        .replace([np.inf, -np.inf], np.nan)
        .fillna("")
    )

    records = safe_df.to_dict(
        orient="records"
    )

    cleaned_records = []

    for record in records:

        clean_record = {}

        for key, value in record.items():

            if isinstance(value, pd.Timestamp):

                clean_record[key] = value.isoformat()

            elif isinstance(value, np.generic):

                clean_record[key] = value.item()

            else:

                clean_record[key] = value

        cleaned_records.append(clean_record)

    return cleaned_records


def safe_image_url(filename):

    if filename not in OUTPUT_IMAGES:
        return ""

    if not (OUTPUT_DIR / filename).is_file():
        return ""

    return f"/output-image/{filename}"


# ============================================================
# 9. DASHBOARD
# ============================================================

@app.route("/")
def dashboard():

    datasets = load_project_datasets()

    sensor_data = get_original_sensor_data(
        datasets
    )

    results = get_results_dataframe(
        datasets
    )

    _, available_start, available_end = (
        get_date_information(sensor_data)
    )

    start_date = request.args.get(
        "start_date",
        ""
    ).strip()

    end_date = request.args.get(
        "end_date",
        ""
    ).strip()

    filtered_data = filter_sensor_data(
        sensor_data,
        start_date,
        end_date
    )

    if "_parsed_date" in filtered_data.columns:

        filtered_data = filtered_data.sort_values(
            "_parsed_date"
        )

    total_readings = len(filtered_data)

    sensor_stats = get_sensor_stats(
        filtered_data
    )

    summary = get_anomaly_summary(
        results,
        "Isolation_Forest"
    )

    recent_records = dataframe_to_records(
        filtered_data.tail(10),
        limit=10
    )

    recent_columns = [
        column
        for column in filtered_data.columns
        if column != "_parsed_date"
    ]

    return render_template(

        "index.html",

        total_readings=total_readings,

        normal_readings=summary[
            "normal_readings"
        ],

        anomaly_count=summary[
            "anomaly_count"
        ],

        anomaly_percentage=summary[
            "anomaly_percentage"
        ],

        sensor_stats=sensor_stats,

        recent_records=recent_records,

        recent_columns=recent_columns,

        available_start=available_start or "",

        available_end=available_end or "",

        selected_start=start_date,

        selected_end=end_date

    )



# ============================================================
# 10. SENSOR TREND API - UPDATED AND DEBUGGED
# ============================================================

@app.route("/sensor-trend-data")
def sensor_trend_data():

    try:
        # Load original sensor measurements
        datasets = load_project_datasets()
        df = get_original_sensor_data(datasets)

        if df.empty:
            print("[SkyGuard API] ERROR: No sensor dataset found.")

            return jsonify({
                "success": False,
                "error": "No original sensor data found.",
                "labels": [],
                "temperature": [],
                "pressure": [],
                "humidity": [],
                "stats": {},
                "total": 0,
                "chart_count": 0
            }), 404

        # Identify date column
        date_column = find_date_column(df)

        if not date_column:
            print("[SkyGuard API] ERROR: Date column not found.")

            return jsonify({
                "success": False,
                "error": "No valid date column found.",
                "labels": [],
                "temperature": [],
                "pressure": [],
                "humidity": [],
                "stats": {},
                "total": 0,
                "chart_count": 0
            }), 400

        # Read date filter parameters
        start_date = request.args.get(
            "start_date", ""
        ).strip()

        end_date = request.args.get(
            "end_date", ""
        ).strip()

        # Validate dates
        start = pd.to_datetime(
            start_date, errors="coerce"
        ) if start_date else None

        end = pd.to_datetime(
            end_date, errors="coerce"
        ) if end_date else None

        if start_date and pd.isna(start):
            return jsonify({
                "success": False,
                "error": "Invalid start date."
            }), 400

        if end_date and pd.isna(end):
            return jsonify({
                "success": False,
                "error": "Invalid end date."
            }), 400

        if start is not None and end is not None and start > end:
            return jsonify({
                "success": False,
                "error": "Start date cannot be after end date."
            }), 400

        # Parse timestamps consistently
        working_df = df.copy()

        working_df["_parsed_date"] = pd.to_datetime(
            working_df[date_column],
            errors="coerce",
            utc=True
        )

        working_df = working_df.dropna(
            subset=["_parsed_date"]
        )

        # Apply inclusive date filtering
        if start is not None:
            start_utc = pd.Timestamp(start).tz_localize("UTC")
            working_df = working_df[
                working_df["_parsed_date"] >= start_utc
            ]

        if end is not None:
            end_utc = pd.Timestamp(end).tz_localize("UTC")
            end_utc = end_utc + pd.Timedelta(days=1)

            working_df = working_df[
                working_df["_parsed_date"] < end_utc
            ]

        # Sort by date
        working_df = working_df.sort_values(
            "_parsed_date"
        )

        total_filtered = len(working_df)

        # Calculate statistics using ALL filtered records
        stats = get_sensor_stats(working_df)

        # No data found
        if working_df.empty:
            print("[SkyGuard API] No records for selected dates.")

            return jsonify({
                "success": True,
                "empty": True,
                "labels": [],
                "temperature": [],
                "pressure": [],
                "humidity": [],
                "stats": {},
                "total": 0,
                "chart_count": 0,
                "available_start": get_date_information(df)[1],
                "available_end": get_date_information(df)[2],
                "message": "No sensor readings found in this date range."
            })

        # Use the latest 100 readings for chart display
        chart_df = working_df.tail(100).copy()

        # Prepare chart labels
        labels = chart_df["_parsed_date"].dt.strftime(
            "%Y-%m-%d %H:%M"
        ).tolist()

        # Prepare numeric chart values
        def get_chart_values(column):

            values = pd.to_numeric(
                chart_df[column],
                errors="coerce"
            )

            return [
                round(float(value), 3) if pd.notna(value) else None
                for value in values
            ]

        temperature = get_chart_values("Temperature (C)")
        pressure = get_chart_values("Pressure (millibars)")
        humidity = get_chart_values("Humidity")

        # Dataset date range
        _, available_start, available_end = (
            get_date_information(df)
        )

        response_data = {
            "success": True,
            "empty": False,
            "labels": labels,
            "temperature": temperature,
            "pressure": pressure,
            "humidity": humidity,
            "stats": stats,
            "total": total_filtered,
            "chart_count": len(chart_df),
            "available_start": available_start,
            "available_end": available_end
        }

        print(
            f"[SkyGuard API] Success: {total_filtered} records, "
            f"{len(chart_df)} chart points."
        )

        return jsonify(response_data)

    except Exception as error:

        app.logger.exception(
            "[SkyGuard API] Sensor trend error"
        )

        return jsonify({
            "success": False,
            "error": str(error),
            "labels": [],
            "temperature": [],
            "pressure": [],
            "humidity": [],
            "stats": {},
            "total": 0,
            "chart_count": 0
        }), 500


# ============================================================
# 11. SENSOR DATA PAGE
# ============================================================

@app.route("/sensor-data")
def sensor_data():

    datasets = load_project_datasets()

    df = get_original_sensor_data(
        datasets
    )

    search_query = request.args.get(
        "search",
        ""
    ).strip()

    if search_query and not df.empty:

        mask = df.astype(str).apply(

            lambda column: column.str.contains(
                search_query,
                case=False,
                na=False,
                regex=False
            )

        ).any(axis=1)

        df = df[mask]

    total_records = len(df)

    display_limit = 200

    displayed_df = df.head(display_limit)

    return render_template(

        "sensor_data.html",

        records=dataframe_to_records(
            displayed_df,
            display_limit
        ),

        columns=df.columns.tolist(),

        total_records=total_records,

        displayed_records=len(displayed_df),

        search_query=search_query

    )


# ============================================================
# 12. ANOMALY DETECTION PAGE
# ============================================================

@app.route("/anomaly-detection")
def anomaly_detection():

    datasets = load_project_datasets()

    sensor_data = get_original_sensor_data(
        datasets
    )

    results = get_results_dataframe(
        datasets
    )

    algorithm = request.args.get(
        "algorithm",
        "Isolation_Forest"
    )

    if algorithm not in ALGORITHMS:
        algorithm = "Isolation_Forest"

    anomaly_mask = get_anomaly_mask(
        results,
        algorithm
    )

    anomalies = (
        results.loc[anomaly_mask].copy()
        if not results.empty
        else pd.DataFrame()
    )

    summary = get_anomaly_summary(
        results,
        algorithm
    )

    # Variables expected by anomaly_detection.html.
    total_readings = summary["evaluated_count"]
    normal_readings = summary["normal_readings"]

    return render_template(

        "anomaly_detection.html",

        records=dataframe_to_records(
            anomalies,
            limit=100
        ),

        algorithm=algorithm,

        anomaly_count=summary["anomaly_count"],

        total_records=total_readings,

        total_readings=total_readings,

        normal_count=normal_readings,

        normal_readings=normal_readings,

        anomaly_percentage=summary[
            "anomaly_percentage"
        ],

        columns=results.columns.tolist(),

        detected_records=len(anomalies),

        sensor_record_count=len(sensor_data)

    )


# ============================================================
# 13. MODEL PERFORMANCE PAGE
# ============================================================

@app.route("/model-performance")
def model_performance():

    datasets = load_project_datasets()

    evaluation_df = datasets.get(
        "evaluation",
        pd.DataFrame()
    )

    comparison_df = datasets.get(
        "comparison",
        pd.DataFrame()
    )

    if evaluation_df.empty:

        evaluation_df = datasets.get(
            "final_results",
            pd.DataFrame()
        )

    evaluation_records = dataframe_to_records(
        evaluation_df,
        limit=100
    )

    comparison_records = dataframe_to_records(
        comparison_df,
        limit=100
    )

    return render_template(

        "model_performance.html",

        evaluation=evaluation_records,

        comparison=comparison_records,

        records=evaluation_records,

        columns=evaluation_df.columns.tolist(),

        comparison_columns=comparison_df.columns.tolist(),

        evaluation_available=not evaluation_df.empty,

        comparison_available=not comparison_df.empty,

        comparison_image=safe_image_url(
            "SkyGuard_Model_Comparison.png"
        ),

        confusion_image=safe_image_url(
            "SkyGuard_Confusion_Matrices.png"
        )

    )


# ============================================================
# 14. OUTPUT IMAGE ROUTE
# ============================================================

@app.route("/output-image/<filename>")
def output_image(filename):

    if filename not in OUTPUT_IMAGES:
        abort(404)

    image_path = OUTPUT_DIR / filename

    if not image_path.is_file():
        abort(404)

    return send_from_directory(
        OUTPUT_DIR,
        filename
    )


# ============================================================
# 15. ABOUT PAGE
# ============================================================

@app.route("/about")
def about():

    return render_template(
        "about.html"
    )


# ============================================================
# 16. HEALTH CHECK
# ============================================================

@app.route("/health")
def health():

    datasets = load_project_datasets()

    sensor_data = get_original_sensor_data(
        datasets
    )

    results = get_results_dataframe(
        datasets
    )

    return jsonify({

        "status": "online",

        "application": "SkyGuard",

        "version": "2.0",

        "framework": "Flask",

        "total_sensor_readings": len(sensor_data),

        "anomaly_results_available": not results.empty,

        "evaluation_results_available": not datasets[
            "evaluation"
        ].empty,

        "comparison_results_available": not datasets[
            "comparison"
        ].empty,

        "algorithms": [
            "Isolation Forest",
            "Local Outlier Factor"
        ],

        "sensor_parameters": SENSOR_COLUMNS

    })


# ============================================================
# 17. RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)

    print("          SKYGUARD WEATHER INTELLIGENCE")

    print("=" * 60)

    print("Dashboard          : http://127.0.0.1:5000")

    print("Sensor Data        : http://127.0.0.1:5000/sensor-data")

    print("Anomaly Detection  : http://127.0.0.1:5000/anomaly-detection")

    print("Model Performance  : http://127.0.0.1:5000/model-performance")

    print("Health Check       : http://127.0.0.1:5000/health")

    print("=" * 60 + "\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
