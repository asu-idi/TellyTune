import os
import json
from datetime import datetime
from collections import defaultdict
from deepdiff import DeepDiff
from utils.constants import OUTPUT_PATH, DEVICE, DB_PATH
from utils.metrics_man import CompleteDataStore

# LOG UTILS
def log_update(update_string, also_print=True):
    """
    Update the log file with the given string and optionally print to console

    Parameters:
    - update_string (str): The string to be updated in the log file
    - also_print (bool): Whether to also print the message to console (default: True)
    """
    if also_print:
        print(update_string)

    current_datetime = datetime.now()
    date_time_string = current_datetime.strftime("%Y-%m-%d %H:%M:%S")
    timestamped_string = f"[{date_time_string}] {update_string}"

    # Write to log file with timestamp
    with open("log.txt" if OUTPUT_PATH is None else 
              f"{OUTPUT_PATH}/log.txt", "a+") as f:
        f.write(timestamped_string + "\n")


# LOG GPT REQUEST AND RESPONSE
def log_gpt_response(prompt, response):
    output_path=f"{OUTPUT_PATH}/gpt_response"

    os.makedirs(output_path, exist_ok=True)
    
    file_index = 1
    while os.path.exists(f"{output_path}/response_{file_index}.txt"):
        file_index += 1
    
    file_path = f"{output_path}/response_{file_index}.txt"
    
    with open(file_path, "w") as f:
        f.write("Prompt:\n")
        f.write(json.dumps(prompt, indent=4) + "\n\n")
        f.write("Response:\n")
        f.write(response + "\n")


# VALIDATION UTILS
def validate_tracefile_setup():
    """Validate tracefile configuration and exit if invalid."""
    from utils.constants import PRE_LOAD_CMD, TEST_NAME
    
    if PRE_LOAD_CMD != "":
        print("[MFN] Pre-load command not provided. Command necessary for TRACEFILE based runs.\n"
              "Run with empty string if tracefile does not need preload. Exiting.")
        log_update("[MFN] Pre-load command not provided. Command necessary for TRACEFILE based runs."
                   "Run with empty string if tracefile does not need preload. Exiting.")
        exit(1)

    if TEST_NAME != "tracefile":
        log_update("[MFN] Test name is not tracefile. You might want to check that.", also_print=True)


# STORE FILE UTILS
def store_db_bench_output(output_folder_name, output_file_name, benchmark_results, 
                          system_metrics, lsm_metrics, options_file, reasoning, changed_value_dict):
    """
    Store the output of db_bench in a file.

    Parameters:
    - output_folder_name (str): Name of the folder to store the output file
    - output_file_name (str): Name of the output file
    - benchmark_results (BenchmarkMetrics): Parsed benchmark metrics
    - system_metrics (SystemMetrics): Parsed system metrics
    - lsm_metrics (LSMMetrics): Parsed LSM metrics associated with the run
    - options_file (str): The options file used to generate the benchmark results
    - reasoning (str): The reasoning behind the options file
    """
    with open(f"{output_folder_name}/{output_file_name}", "a+") as f:
        # Write benchmark and system metrics
        f.write("# " + json.dumps(benchmark_results.to_dict()) + "\n\n")
        
        if benchmark_results.error is None:
            f.write("# " + json.dumps(system_metrics.to_dict()) + "\n\n")
            f.write("# " + json.dumps(lsm_metrics.to_dict()) + "\n\n")
        
        # Write the options_file it self
        f.write(options_file + "\n")

        # Write the reasoning
        for line in reasoning.splitlines():
            f.write(f"# {line}\n")
        
        # Write the changed value
        if changed_value_dict is not None:
            f.write("\n# The changed values were:\n\n")
            for key, value in changed_value_dict.items():
                f.write(f"# {key}={value}\n")

def store_best_option_file(complete_store: CompleteDataStore, output_folder_dir: str):
    """Save best-performing options file"""
    records = complete_store.ordered_outputs()

    payload = max(records, key=lambda p: (p.benchmark_metrics.ops_per_sec or -1))
    with open(f"{output_folder_dir}/best_options.ini", "w") as f:
        f.write(payload.options_text)
        for line in payload.reasoning.splitlines():
            f.write("# " + line + "\n")

def store_diff_options_list(options_list, output_folder_dir):
    # Calculate differences between options_list
    differences = calculate_differences(options_list)
    changed_fields_frequency = defaultdict(lambda: 0)

    with open(f"{output_folder_dir}/diffOptions.txt", 'w') as f:
        for i, diff in enumerate(differences, start=1):
            f.write(f"[MFN] Differences between iteration {i} and iteration {i + 1}: \n")
            f.write(json.dumps(diff, indent=4))
            f.write("\n")
            f.write("=" * 50)
            f.write("\n\n")

            if "values_changed" in diff:
                for key in diff["values_changed"]:
                    changed_fields_frequency[key] += 1

        f.write("\n\n[MFN] Changed Fields Frequency:\n")
        f.write(json.dumps(changed_fields_frequency, indent=4))

# OTHER UTILS
def calculate_differences(iterations):
    """
    Function to calculate the differences between the iterations

    Parameters:
    - iterations (list): A list of the iterations

    Returns:
    - differences (list): A list of the differences between the iterations
    """
    differences = []
    for i in range(1, len(iterations)):
        diff = DeepDiff(iterations[i-1], iterations[i])
        differences.append(diff)
    return differences
