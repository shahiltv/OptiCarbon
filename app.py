from pathlib import Path
import pandas as pd
import json
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    jsonify
)

from src.dashboard_service import (
    load_historical_data,
    build_dashboard_data,
)


from src.module_4 import run_module4
from src.module_5 import run_module5
from src.module_6 import run_module6
from src.module_7 import run_module7
from src.module_8 import run_module8
from src.module_9 import (run_module9,OUTPUT_DIR as MODULE9_DIR,)
from src.module_10 import run_module10
from src.module_11 import(whatif_meta,simulate_request,sweep_request,list_saved,save_scenario, delete_scenario,compare_saved_scenarios,)


BASE_DIR = Path(r"D:\Project -CO2\OptiCarbon")
UPLOAD_DIR = BASE_DIR / "data" / "New_batch"
MODULE4_OUTPUT = BASE_DIR / "outputs" / "module4" / "next_hour_results.csv"
MODULE5_OUTPUT = BASE_DIR / "outputs" / "module5" / "anomaly_results.csv"
MODULE6_DIR = BASE_DIR / "outputs" / "module6"
MODULE7_OUTPUT = BASE_DIR / "outputs" / "module7"
MODULE7_SUMMARY = MODULE7_OUTPUT / "financial_summary.csv"
MODULE7_RANKING = MODULE7_OUTPUT / "financial_ranking.csv"
MODULE7_DETAIL = MODULE7_OUTPUT / "financial_valuation.csv"

MODULE8_OUTPUT = BASE_DIR / "outputs" / "module8"
MODULE8_SUMMARY = MODULE8_OUTPUT / "future_outcome_summary.csv"
MODULE8_RANKING = MODULE8_OUTPUT / "future_outcome_machine_ranking.csv"
HISTORY_PATH = BASE_DIR / "data" / "preprocessed" / "co2_plant_processed.csv"
MODULE3_MODEL = BASE_DIR / "models" / "module3" / "module_3_models.joblib"
MODULE10_DIR = BASE_DIR / "outputs" / "module10"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.secret_key = "replace-with-a-private-random-secret"
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024


def file_ready(path):
    return path.exists() and path.is_file() and path.stat().st_size > 0

def read_csv_safe(path):
    if not file_ready(path):
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except Exception:
        app.logger.exception("Could not read CSV: %s", path)
        return pd.DataFrame()


def dataframe_records(df):
    if df is None or df.empty:
        return []

    safe_df = df.copy()
    safe_df = safe_df.astype(object).where(pd.notna(safe_df), None)

    return safe_df.to_dict(orient="records")


def run_module_safely(module_function, module_name):
    try:
        module_function()
        flash(f"{module_name} completed successfully.", "success")
        return True

    except Exception as exc:
        app.logger.exception("%s failed", module_name)
        flash(f"{module_name} failed: {exc}", "error")
        return False

@app.route("/")
def overview():
    df, error = load_historical_data()

    if df is None:
        return render_template(
            "overview.html",
            dashboard=None,
            error=error or (
                "Historical dataset not found. "
                "Check the configured dataset paths."
            ),
        ), 200

    dashboard = build_dashboard_data(df)

    return render_template(
        "overview.html",
        dashboard=dashboard,
        error=None,
    )


@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    result = prediction_results = None

    if request.method == "POST":
        file = request.files.get("csv_file")

        if not file or not file.filename:
            flash("Please select a CSV file.", "error")
            return redirect(url_for("prediction"))

        if Path(file.filename).suffix.lower() != ".csv":
            flash("Please upload a CSV file.", "error")
            return redirect(url_for("prediction"))

        try:
            uploaded_df = pd.read_csv(file)

            if uploaded_df.empty:
                raise ValueError("The uploaded CSV contains no rows.")

            preview = uploaded_df.head(10).astype(object)
            preview = preview.where(pd.notna(preview), None)

            result = {
                "filename": Path(file.filename).name,
                "row_count": len(uploaded_df),
                "columns": preview.columns.tolist(),
                "rows_preview": preview.to_dict("records"),
            }

            output_df = run_module4(uploaded_df)

            if output_df is None or output_df.empty:
                raise ValueError("Module 4 returned no results.")

            output_df = output_df.replace([float("inf"), float("-inf")], float("nan"))
            output_df = output_df.astype(object).where(pd.notna(output_df), None)
            prediction_results = output_df.to_dict("records")

            flash("Module 4 completed successfully.", "success")
         

        except Exception as exc:
            app.logger.exception("Module 4 failed")
            result = None
            prediction_results = None
            flash(f"Processing failed: {exc}", "error")

    return render_template(
        "prediction.html",
        result=result,
        prediction_results=prediction_results,
    )

@app.route("/anomaly", methods=["GET"])
def anomaly():
    results = []
    stats = {
        "total_records": 0,
        "anomalies": 0,
        "normal": 0,
        "anomaly_rate": 0,
    }

    prediction_ready = (
        MODULE4_OUTPUT.exists()
        and MODULE4_OUTPUT.stat().st_size > 0
    )

    detection_ready = False
    empty_message = "Run Module 4 prediction first."

    if prediction_ready:
        empty_message = (
            "Click Run Anomaly Detection to analyse the latest predictions."
        )

        if (
            MODULE5_OUTPUT.exists()
            and MODULE5_OUTPUT.stat().st_mtime
            >= MODULE4_OUTPUT.stat().st_mtime
        ):
            try:
                df = pd.read_csv(MODULE5_OUTPUT)

                if "is_anomaly" in df.columns:
                    anomaly_flags = (
                        df["is_anomaly"]
                        .fillna(False)
                        .astype(bool)
                    )
                elif "anomaly_status" in df.columns:
                    anomaly_flags = (
                        df["anomaly_status"]
                        .eq("Anomaly")
                    )
                else:
                    raise ValueError(
                        "Module 5 output is missing anomaly status columns."
                    )

                detection_ready = True
                stats["total_records"] = len(df)
                stats["anomalies"] = int(anomaly_flags.sum())
                stats["normal"] = len(df) - stats["anomalies"]
                stats["anomaly_rate"] = round(
                    stats["anomalies"] / len(df) * 100, 2
                ) if len(df) else 0

                results_df = df.astype(object).where(
                    pd.notna(df), None
                )
                results = results_df.to_dict("records")

                empty_message = (
                    "No anomalies were detected."
                    if results
                    else "No anomaly records were generated."
                )

            except Exception:
                app.logger.exception("Failed to load Module 5 results")
                empty_message = (
                    "Could not load anomaly results. "
                    "Run detection again or check the application logs."
                )

    return render_template(
        "anomaly.html",
        results=results,
        stats=stats,
        prediction_ready=prediction_ready,
        detection_ready=detection_ready,
        empty_message=empty_message,
    )

@app.route("/anomaly", methods=["POST"])
def run_anomaly_detection():

    if (
        not MODULE4_OUTPUT.exists()
        or MODULE4_OUTPUT.stat().st_size == 0
    ):
        flash("Please run Module 4 prediction first.", "error")
        return redirect(url_for("anomaly"))

    try:
        run_module5()

        if not MODULE5_OUTPUT.exists():
            raise FileNotFoundError(
                "Module 5 did not create anomaly_results.csv."
            )

        flash(
            "Anomaly detection completed successfully.",
            "success",
        )

    except Exception:
        app.logger.exception("Module 5 execution failed")
        flash(
            "Anomaly detection failed. Check the application logs.",
            "error",
        )

    return redirect(url_for("anomaly"))


@app.route("/ranking", methods=["GET", "POST"])
def ranking():

    if request.method == "POST":
        success = run_module_safely(
            run_module6,
            "Module 6 hotspot ranking"
        )

        if success:
            return redirect(url_for("ranking"))

    ranking_path = MODULE6_DIR / "hotspot_ranking.csv"

    ranking_df = read_csv_safe(ranking_path)

    total_excess_co2 = 0.0
    total_excess_energy = 0.0
    machine_count = 0
    anomaly_machine_count = 0
    rankings = []

    if not ranking_df.empty:

        # Calculate KPI values
        ranking_df["excess_co2_kg"] = pd.to_numeric(
            ranking_df["excess_co2_kg"],
            errors="coerce"
        ).fillna(0)

        ranking_df["excess_energy_kwh"] = pd.to_numeric(
            ranking_df["excess_energy_kwh"],
            errors="coerce"
        ).fillna(0)

        ranking_df["anomaly_count"] = pd.to_numeric(
            ranking_df["anomaly_count"],
            errors="coerce"
        ).fillna(0)

        total_excess_co2 = ranking_df[
            "excess_co2_kg"
        ].sum()

        total_excess_energy = ranking_df[
            "excess_energy_kwh"
        ].sum()

        # Machine statistics
        machine_count = ranking_df["machine_id"].nunique()

        anomaly_machine_count = ranking_df.loc[
            ranking_df["anomaly_count"] > 0,
            "machine_id"
        ].nunique()

        # Convert DataFrame to template records
        clean_df = ranking_df.astype(object).where(
            pd.notna(ranking_df),
            None
        )

        rankings = clean_df.to_dict(orient="records")

    print("\n--- FLASK MODULE 6 DEBUG ---")
    print("CSV Path:", ranking_path)
    print("CSV Exists:", ranking_path.exists())
    print("DataFrame Shape:", ranking_df.shape)
    print("Machine Count:", machine_count)
    print("Anomaly Machines:", anomaly_machine_count)
    print("Template Records:", len(rankings))
    print("---------------------------\n")

    return render_template(
        "ranking.html",
        rankings=rankings,
        ranking_ready=len(rankings) > 0,
        total_excess_co2=total_excess_co2,
        total_excess_energy=total_excess_energy,
        machine_count=machine_count,
        anomaly_machine_count=anomaly_machine_count
    )

# MODULE 7: FINANCIAL IMPACT
# ============================================================

@app.route("/finance", methods=["GET"])
def finance():
    summary = {}
    machines = []
    records = []
    error = None

    try:
        if not MODULE7_SUMMARY.exists() or not MODULE7_RANKING.exists():
            error = "No financial valuation results yet. Run Module 7."
        else:
            summary_df = pd.read_csv(MODULE7_SUMMARY)
            ranking_df = pd.read_csv(MODULE7_RANKING)

            if not summary_df.empty:
                summary = summary_df.iloc[0].to_dict()

            ranking_df = ranking_df.sort_values("financial_rank")

            ranking_df = ranking_df.replace(
                [float("inf"), float("-inf")], float("nan")
            ).fillna(0)

            machines = ranking_df.to_dict("records")

            if MODULE7_DETAIL.exists():
                detail_df = pd.read_csv(MODULE7_DETAIL)

                detail_df = detail_df.replace(
                    [float("inf"), float("-inf")], float("nan")
                ).fillna(0)

                # Show the latest 100 records in the browser.
                records = detail_df.tail(100).to_dict("records")

    except Exception as exc:
        app.logger.exception("Failed to load Module 7 results")
        error = str(exc)

    return render_template(
        "finance.html",
        summary=summary,
        machines=machines,
        records=records,
        error=error,
    )


@app.route("/finance/run", methods=["POST"])
def finance_run():
    try:
        if (
            not MODULE5_OUTPUT.exists()
            or MODULE5_OUTPUT.stat().st_size == 0
        ):
            flash(
                "Please run Module 5 Anomaly Detection first.",
                "error",
            )
            return redirect(url_for("finance"))

        summary, ranking, detail = run_module7()

        if not MODULE7_SUMMARY.exists() or not MODULE7_RANKING.exists():
            raise FileNotFoundError(
                "Module 7 did not generate its expected output files."
            )

        flash(
            "Financial valuation completed successfully.",
            "success",
        )

    except Exception:
        app.logger.exception("Module 7 execution failed")
        flash(
            "Financial valuation failed. Check the application logs.",
            "error",
        )

    return redirect(url_for("finance"))

@app.route("/future")
def future():

    return render_template(
        "future.html",
        summary=None,
        machine_records=[],
        message=None,
        error=None
    )


@app.route("/future/run", methods=["POST"])
def future_run():

    try:

        result = run_module8()

        summary = result["summary"].iloc[0].to_dict()

        machine_records = (
            result["machine_impact"].to_dict(orient="records")
            if not result["machine_impact"].empty
            else []
        )

        return render_template(
            "future.html",
            summary=summary,
            machine_records=machine_records,
            message="Future outcome analysis completed successfully.",
            error=None
        )

    except Exception as e:

        print("MODULE 8 ERROR:", str(e))

        return render_template(
            "future.html",
            summary=None,
            machine_records=[],
            message=None,
            error=str(e)
        )

# =========================================================
# MODULE 9 – EXPLAINABLE AI
# =========================================================

def load_module9_results():

    stats = {
        "total_anomalies": 0,
        "energy_explanations": 0,
        "co2_explanations": 0,
        "statistical_explanations": 0,
        "root_cause_explanations": 0,
        "status": "not_run",
    }

    def load_json(filename, default):
        path = MODULE9_DIR / filename

        if not file_ready(path):
            return default

        try:
            with open(path, encoding="utf-8") as file:
                return json.load(file)
        except (OSError, json.JSONDecodeError):
            app.logger.exception("Could not load %s", filename)
            return default

    def load_csv(filename):
        path = MODULE9_DIR / filename
        df = read_csv_safe(path)
        return dataframe_records(df)

    saved_stats = load_json("run_info.json", {})

    if isinstance(saved_stats, dict):
        stats.update(saved_stats)

    anomalies = load_json("explanation_summary.json", [])
    importance_df = read_csv_safe(
        MODULE9_DIR / "feature_importance.csv"
    )

    importance = {
        "energy": [],
        "co2": [],
    }

    if not importance_df.empty:
        for target, key in [
            ("total_energy_kwh_eq", "energy"),
            ("co2_actual_kg", "co2"),
        ]:
            selected = importance_df[
                importance_df["target"].astype(str) == target
            ].copy()

            selected["mean_absolute_shap"] = pd.to_numeric(
                selected["mean_absolute_shap"],
                errors="coerce",
            )

            selected = selected.dropna(
                subset=["mean_absolute_shap"]
            ).sort_values(
                "mean_absolute_shap",
                ascending=False,
            )

            importance[key] = dataframe_records(
                selected.head(10)
            )

 
    statistical = load_csv(
        "statistical_explanations.csv"
    )

    root_cause = load_csv(
        "actual_root_cause.csv"
    )

    stats["statistical_explanations"] = len(statistical)
    stats["root_cause_explanations"] = len(root_cause)

    if isinstance(anomalies, list):
        stats["energy_explanations"] = sum(
            item.get("target") == "total_energy_kwh_eq"
            for item in anomalies
        )
        stats["co2_explanations"] = sum(
            item.get("target") == "co2_actual_kg"
            for item in anomalies
        )

    return {
        "stats": stats,
        "anomalies": anomalies,
        "statistical": statistical,
        "root_cause": root_cause,
        "importance": importance,
    }


@app.route("/explainability")
def explainability():

    return render_template(
        "exp.html",
        **load_module9_results()
    )


@app.route("/explainability/run", methods=["POST"])
def run_explainability():

    try:
        app.logger.info("Starting Module 9 from Flask")

        result = run_module9()

        
        from src.module_9 import OUTPUT_DIR
        stat_path = OUTPUT_DIR / "statistical_explanations.csv"

        print("FLASK MODULE 9 OUTPUT:", OUTPUT_DIR.resolve())
        print("STATISTICAL FILE EXISTS:", stat_path.exists())

        if stat_path.exists():
            print("STATISTICAL FILE ROWS:", len(pd.read_csv(stat_path)))
        required_files = [
            "explanation_summary.json",
            "statistical_explanations.csv",
            "actual_root_cause.csv",
            "feature_importance.csv",
            "run_info.json",
        ]

        missing = [
            name for name in required_files
            if not file_ready(MODULE9_DIR / name)
        ]

        if missing:
            raise FileNotFoundError(
                f"Module 9 output files missing: {missing}"
            )

        statistical_df = pd.read_csv(
            MODULE9_DIR / "statistical_explanations.csv"
        )

        app.logger.info(
            "Module 9 completed | Statistical rows: %s | Summary: %s",
            len(statistical_df),
            result,
        )

        if statistical_df.empty:
            flash(
                "Module 9 completed, but no statistical explanations "
                "were generated. Check Module 9 logs and anomaly flags.",
                "warning",
            )
        else:
            flash(
                "Module 9 Explainable AI completed successfully.",
                "success",
            )

    except Exception as exc:
        app.logger.exception("Module 9 execution failed")
        flash(f"Module 9 failed: {exc}", "error")

    return redirect(url_for("explainability"))


@app.route("/explainability/results")
def explainability_results():

    return jsonify(load_module9_results())



def load_module10_results():

    results_path = MODULE10_DIR / "optimization_results.csv"
    summary_path = MODULE10_DIR / "optimization_summary.json"

    recommendations = []
    summary = {
        "status": "not_run",
        "recommendation_count": 0,
        "actionable_count": 0,
        "exploratory_count": 0,
        "diagnostic_count": 0,
        "expected_energy_reduction_kwh": 0,
        "expected_co2_reduction_kg": 0,
        "energy_cost_savings_inr": 0,
        "carbon_cost_savings_inr": 0,
        "total_estimated_savings_inr": 0,
        "failed_records": 0,
    }

    # Load optimization results
    if file_ready(results_path):

        try:
            df = pd.read_csv(results_path)

            if not df.empty:

                df = df.replace(
                    [float("inf"), float("-inf")],
                    float("nan"),
                )

                recommendations = dataframe_records(df)

        except Exception:
            app.logger.exception(
                "Could not load Module 10 results."
            )

    # Load optimization summary
    if file_ready(summary_path):

        try:
            saved_summary = json.loads(
                summary_path.read_text(encoding="utf-8")
            )

            if isinstance(saved_summary, dict):
                summary.update(saved_summary)

        except Exception:
            app.logger.exception(
                "Could not load Module 10 summary."
            )

    return recommendations, summary


@app.route("/optimization", methods=["GET"])
def optimization():

    recommendations, summary = load_module10_results()

    return render_template(
        "opti.html",
        recommendations=recommendations,
        summary=summary,
    )


@app.route("/optimization/run", methods=["POST"])
def optimization_run():

    try:

        if not file_ready(MODULE5_OUTPUT):

            flash(
                "Please run Module 5 anomaly detection first.",
                "warning",
            )

            return redirect(url_for("optimization"))

        summary = run_module10()

        if not isinstance(summary, dict):
            raise ValueError(
                "Module 10 returned an invalid summary."
            )

        if summary.get("status") == "no_anomalies":

            flash(
                "No anomalous records were found.",
                "info",
            )

        elif summary.get("status") == "no_recommendations":

            flash(
                "Optimization finished, but no recommendations "
                "could be generated. Review the optimization errors "
                "and control-parameter configuration.",
                "warning",
            )

        else:
            flash(
                f"Optimization completed: "
                f"{summary.get('actionable_count', 0)} actionable, "
                f"{summary.get('exploratory_count', 0)} exploratory and "
                f"{summary.get('diagnostic_count', 0)} diagnostic recommendations.",
                "success",
            )

            if summary.get("failed_records", 0) > 0:

                flash(
                    f"{summary['failed_records']} records could not "
                    "be processed. Check optimization_errors.csv.",
                    "warning",
                )

    except Exception as exc:

        app.logger.exception(
            "Module 10 execution failed."
        )

        flash(
            f"Optimization failed: {exc}",
            "danger",
        )

    return redirect(url_for("optimization"))


def _whatif_json_error(message, status=400):
    return jsonify({"ok": False, "error": str(message)}), status


@app.route("/what-if", methods=["GET"])
def what_if():
    try:
        meta = whatif_meta()
    except Exception as exc:
        app.logger.exception("Could not build Module 11 metadata")
        meta = {"status": "error", "message": str(exc), "sources": [], "machines": [],
                "presets": [], "levers": {}, "default_source": "", "economics": {}}
    return render_template("what.html", meta=meta)


@app.route("/what-if/simulate", methods=["POST"])
def what_if_simulate():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _whatif_json_error("Send a JSON body.")
    try:
        return jsonify(simulate_request(payload))
    except (ValueError, FileNotFoundError) as exc:
        return _whatif_json_error(exc)
    except Exception:
        app.logger.exception("Module 11 simulation failed")
        return _whatif_json_error("Simulation failed. Check application logs.", 500)


@app.route("/what-if/sweep", methods=["POST"])
def what_if_sweep():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _whatif_json_error("Send a JSON body.")
    try:
        return jsonify(sweep_request(payload))
    except (ValueError, FileNotFoundError) as exc:
        return _whatif_json_error(exc)
    except Exception:
        app.logger.exception("Module 11 sensitivity analysis failed")
        return _whatif_json_error("Sensitivity analysis failed. Check logs.", 500)


@app.route("/what-if/saved", methods=["GET"])
def what_if_saved_list():
    return jsonify({"ok": True, "items": list_saved()})


@app.route("/what-if/saved", methods=["POST"])
def what_if_saved_create():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _whatif_json_error("Send a JSON body.")
    try:
        result = simulate_request(payload)
        item = save_scenario(payload.get("name"), payload, result)
        return jsonify({"ok": True, "item": item})
    except (ValueError, FileNotFoundError) as exc:
        return _whatif_json_error(exc)
    except Exception:
        app.logger.exception("Could not save Module 11 scenario")
        return _whatif_json_error("Could not save scenario.", 500)


@app.route("/what-if/compare", methods=["POST"])
def what_if_compare():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _whatif_json_error("Send a JSON body.")
    try:
        return jsonify(compare_saved_scenarios(payload.get("scenario_ids")))
    except ValueError as exc:
        return _whatif_json_error(exc)
    except Exception:
        app.logger.exception("Could not compare saved scenarios")
        return _whatif_json_error("Scenario comparison failed.", 500)


@app.route("/what-if/saved/<scenario_id>", methods=["DELETE"])
def what_if_saved_delete(scenario_id):
    if delete_scenario(scenario_id):
        return jsonify({"ok": True})
    return _whatif_json_error("Scenario not found.", 404)

@app.after_request
def no_cache_for_whatif(resp):
    if request.path.startswith(("/static/", "/what-if")):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/what-if/meta", methods=["GET"])
def what_if_meta():
    try:
        return jsonify(whatif_meta())
    except Exception as exc:
        app.logger.exception("Module 11 metadata failed")
        return _whatif_json_error(exc, 500)


    
if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False
    )