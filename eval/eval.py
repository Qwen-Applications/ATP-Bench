import json
import pandas as pd
import os
import numpy as np
import glob

# =============================================================================
# Helper: Format DataFrame
# =============================================================================
def format_dataframe(df_in):
    """Format numeric columns into percentages or rounded strings based on column names."""
    df_out = df_in.copy()
    for col in df_out.columns:
        if "(%)" in col:
            df_out[col] = df_out[col].apply(lambda x: "-" if pd.isna(x) else f"{round(x, 2)}%")
        elif "Count" in col:
            df_out[col] = df_out[col].apply(lambda x: "-" if pd.isna(x) else f"{round(x, 2)}")
    return df_out

# =============================================================================
# Core Logic: Process Single JSONL File
# =============================================================================
def process_single_judge_file(input_jsonl, output_dir):
    """
    Processes a single judge file and generates statistical reports across three dimensions.
    Returns: (Overall Mean Series, Base Filename) for leaderboard generation.
    """
    base_name = os.path.splitext(os.path.basename(input_jsonl))[0]
    data = []
    error_count = 0

    try:
        with open(input_jsonl, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue
                
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"  Line {line_num}: JSON parsing failed: {e}")
                    error_count += 1
                    continue

                evaluation = item.get("judge_evaluation", {})

                # --- Robustness Check ---
                # Skip items with explicit errors in judge output
                if "error" in evaluation:
                    error_count += 1
                    continue

                # Retrieve data from the three Agents (keys match previous judge script)
                agent1_data   = evaluation.get("agent1_precision_report") or evaluation.get("agent1", {})
                agent2_recall = evaluation.get("agent2_recall_report") or evaluation.get("agent2", {})
                agent3_data   = evaluation.get("agent3_chief") or evaluation.get("agent3", {})

                # Validate data integrity
                if not isinstance(agent1_data, dict) or \
                   not isinstance(agent2_recall, dict) or \
                   not isinstance(agent3_data, dict):
                    error_count += 1
                    continue

                # --- Agent 3: Holistic Score ---
                total_score_100 = agent3_data.get("final_score_100", None)
                if total_score_100 is None or not isinstance(total_score_100, (int, float)):
                    error_count += 1
                    continue

                # --- Agent 2: Recall Statistics ---
                missed_count = agent2_recall.get("missed_count", 0)

                # --- Agent 1: Precision Metrics ---
                tools_a1 = agent1_data.get("tool_calls_evaluation", [])

                a1_metrics = {"1a_pass": [], "2a_pass": [], "survived": [], "success": []}
                a1_scores  = {"1b": [], "1c": [], "2b": [], "2c": []}

                for t in tools_a1:
                    if not isinstance(t, dict):
                        continue

                    # Basic pass rates
                    is_survived = bool(t.get("SURVIVED", False))
                    a1_metrics["1a_pass"].append(100.0 if t.get("1a_necessity_pass") else 0.0)
                    a1_metrics["2a_pass"].append(100.0 if t.get("2a_tool_choice_pass") else 0.0)
                    # a1_metrics["survived"].append(100.0 if is_survived else 0.0)

                    # --- Success Rate Logic ---
                    # A tool is "Successful" only if it is a "Survivor" AND scores 2 on all metadata dimensions.
                    is_successful = False
                    scores = t.get("scores", {})
                    
                    if is_survived and isinstance(scores, dict) and len(scores) > 0:
                        # Check if all metadata dimensions (1b, 1c, 2b, 2c) equal 2
                        is_successful = all(scores.get(k) == 2 for k in ["1b", "1c", "2b", "2c"])
                    
                    a1_metrics["success"].append(100.0 if is_successful else 0.0)

                    # Detail Scores (Average of 1b, 1c, etc. converted to percentage)
                    if isinstance(scores, dict):
                        for key in ["1b", "1c", "2b", "2c"]:
                            if key in scores and isinstance(scores[key], (int, float)):
                                a1_scores[key].append((scores[key] / 2.0) * 100)

                # --- Compile Record ---
                record = {
                    "category": item.get("category", "Unknown"),
                    "intent":   item.get("intent",   "Unknown"),

                    "Total_Score(%)":            float(total_score_100),
                    "Success_Rate(%)":           np.mean(a1_metrics["success"]) if a1_metrics["success"] else np.nan,
                    "Missed_Images_Count":       float(missed_count),

                    "1a_Necessity_PassRate(%)":  np.mean(a1_metrics["1a_pass"]) if a1_metrics["1a_pass"] else np.nan,

                    # "Survival_Rate(%)":          np.mean(a1_metrics["survived"]) if a1_metrics["survived"] else np.nan,
                    
                    "1b_Position(%)":            np.mean(a1_scores["1b"]) if a1_scores["1b"] else np.nan,
                    "1c_Structure(%)":           np.mean(a1_scores["1c"]) if a1_scores["1c"] else np.nan,

                    "2a_ToolChoice_PassRate(%)": np.mean(a1_metrics["2a_pass"]) if a1_metrics["2a_pass"] else np.nan,
                    "2b_Params(%)":              np.mean(a1_scores["2b"]) if a1_scores["2b"] else np.nan,
                    "2c_Format(%)":              np.mean(a1_scores["2c"]) if a1_scores["2c"] else np.nan,
                }

                data.append(record)

    except FileNotFoundError:
        print(f"Error: File not found {input_jsonl}")
        return None, base_name

    print(f"[{base_name}] Read {len(data)} valid records (skipped {error_count} exceptions).")

    if not data:
        return None, base_name

    df = pd.DataFrame(data)
    # Filter columns that need aggregation
    agg_cols = [c for c in df.columns if "(%)" in c or "Count" in c]

    # Report A: Overall Average
    overall_mean = df[agg_cols].mean()
    overall_report = pd.DataFrame([overall_mean])
    overall_report = format_dataframe(overall_report)
    overall_report.insert(0, "Metric", "Overall Average")
    overall_report.to_csv(
        os.path.join(output_dir, f"{base_name}_overall.csv"),
        index=False, encoding="utf-8-sig"
    )

    # Report B: Category Breakdown
    cat_report = df.groupby("category")[agg_cols].mean().reset_index()
    cat_report = format_dataframe(cat_report)
    cat_report.to_csv(
        os.path.join(output_dir, f"{base_name}_category.csv"),
        index=False, encoding="utf-8-sig"
    )

    # Report C: Category x Intent Breakdown
    cat_intent_report = df.groupby(["category", "intent"])[agg_cols].mean().reset_index()
    cat_intent_report = format_dataframe(cat_intent_report)
    cat_intent_report.to_csv(
        os.path.join(output_dir, f"{base_name}_category_intent.csv"),
        index=False, encoding="utf-8-sig"
    )

    return overall_mean, base_name

# =============================================================================
# Main: Supports single file or batch directory processing
# =============================================================================
def main(input_path, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"📁 Created output directory: {output_dir}")

    files_to_process = []

    if os.path.isfile(input_path):
        if input_path.endswith('.jsonl'):
            files_to_process.append(input_path)
        else:
            print("Input must be a .jsonl file.")
            return
    elif os.path.isdir(input_path):
        files_to_process = glob.glob(os.path.join(input_path, "*.jsonl"))
        print(f"Found {len(files_to_process)} .jsonl files for batch processing...")
    else:
        print("Input path does not exist.")
        return

    leaderboard_data = []

    for file_path in files_to_process:
        print(f"\n--- Processing: {os.path.basename(file_path)} ---")
        overall_mean, model_name = process_single_judge_file(file_path, output_dir)

        if overall_mean is not None:
            row_data = {"Model": model_name}
            row_data.update(overall_mean.to_dict())
            leaderboard_data.append(row_data)

    if leaderboard_data:
        print("\n Generating Overall Leaderboard...")
        leaderboard_df = pd.DataFrame(leaderboard_data)

        if "Total_Score(%)" in leaderboard_df.columns:
            leaderboard_df = leaderboard_df.sort_values(by="Total_Score(%)", ascending=False)

        leaderboard_df = format_dataframe(leaderboard_df)
        leaderboard_path = os.path.join(output_dir, "00_Leaderboard_Overall.csv")
        leaderboard_df.to_csv(leaderboard_path, index=False, encoding="utf-8-sig")

        print(f"Leaderboard saved to: {leaderboard_path}")
        print("\n All tasks complete!")


if __name__ == "__main__":
    BASE_DIR = ""
    INPUT_PATH = os.path.join(BASE_DIR, "eval/final_results")
    OUTPUT_DIR = os.path.join(BASE_DIR, "eval/final_results/reports")
    main(input_path=INPUT_PATH, output_dir=OUTPUT_DIR)
