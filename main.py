import os

import utils.constants as constants
from utils.graph import plot_bar, plot_line
from utils.system_operations.fio_runner import get_fio_result
from options_files.ops_options_file import parse_option_file_to_dict, get_initial_options_file

import rocksdb.subprocess_manager as spm
from utils.utils import log_update, store_best_option_file, store_diff_options_list, validate_tracefile_setup
from utils.system_operations.get_sys_info import system_info
from gpt.prompts_generator import generate_option_file_with_gpt
from trace_analyzer.analyzer import analyze_tracefile, generate_trace_model, save_model_as_json
from utils.metrics_man import CompleteDataStore, IterationIndex, IterationData


def run_initial_benchmark(output_folder_dir, complete_store: CompleteDataStore) -> IterationData:
    """Run the initial benchmark and return results."""
    options, reasoning = get_initial_options_file()

    is_error, iter_output = spm.benchmark(
        options, output_folder_dir, reasoning, None, IterationIndex(0, 0), None, complete_store, [])

    if is_error:
        log_update("[MFN] Failed to benchmark with the initial options file. Exiting.", also_print=True)
        exit(1)

    iter_output.parsed_options = parse_option_file_to_dict(iter_output.options_text)
    complete_store.add_record(IterationIndex(0, 0), iter_output)

    return iter_output

def generate_graphs(complete_store: CompleteDataStore, output_folder_dir):
    """Generate performance graphs from recorded iterations."""
    plot_bar(complete_store.ops_per_sec_series(), f"Operations Per Second - {constants.TEST_NAME}",
             f"{output_folder_dir}/combined_ops_bar.png")
    plot_line(complete_store.ops_time_series_list(), "Operations Per Second Over Iterations",
              f"{output_folder_dir}/combined_ops_line.png", multiple=True)

def run_gpt_optimization_iteration(i, complete_store: CompleteDataStore, db_bench_args, fio_result, 
                                   trace_result, previous_iter_output: IterationData, output_folder_dir):
    """Run a single optimization iteration with retry logic and return its iter_output."""
    log_update("-" * 50, also_print=True)
    log_update(f"[MFN] Starting iteration {i}", also_print=True)
    log_update(f"[MFN] Querying LLM for next options file", also_print=True)
    
    temperature = 0.4
    retry_counter = 5
    generated = False

    for gpt_query_count in range(retry_counter, 0, -1):
        # Generate new options file with retry limit of 5
        new_options_file, db_bench_args, reasoning, changed_value_dict = generate_option_file_with_gpt(
            complete_store, db_bench_args, system_info(fio_result), trace_result, temperature)
        
        if new_options_file is None:
            log_update(f"[MFN] Failed to generate options file. Retrying. Retries left: {gpt_query_count - 1}", also_print=True)
            continue

        # Parse output
        previous_state = previous_iter_output.benchmark_metrics
        is_error, iter_output = spm.benchmark(
            new_options_file, output_folder_dir, reasoning, changed_value_dict, IterationIndex(i, 0), previous_state, complete_store, db_bench_args)
        
        if is_error:
            log_update(f"[MFN] Benchmark failed. Retrying with new options file. Retries left: {gpt_query_count - 1}", also_print=True)
            temperature += 0.1
            continue
        else:
            generated = True
            break

    if not generated:
        log_update("[MFN] Failed to generate options file over 5 times. Exiting.", also_print=True)
        exit(1)
    
    iter_output.parsed_options = parse_option_file_to_dict(iter_output.options_text)
    complete_store.add_record(IterationIndex(i, 0), iter_output)

    return iter_output, db_bench_args

def main():
    """
    Main function to run the project. This function will run the db_bench with the initial options file and then
    generate new options files using GPT API and run db_bench with the new options file. This function will also
    store the output of db_bench in a file. The output file will contain the benchmark results, the options file
    used to generate the benchmark results and the reasoning behind the options file as provided by the GPT API.
    There will be a separate file for each iteration.
    """

    # initialize variables
    complete_store = CompleteDataStore()

    # Set up the path
    output_folder_dir = constants.OUTPUT_PATH
    os.makedirs(output_folder_dir, exist_ok=True)
    os.makedirs(constants.DB_PATH, exist_ok=True)
    log_update(f"[UTL] Using database path: {constants.DB_PATH}", also_print=True)
    fio_result = get_fio_result(constants.FIO_RESULT_PATH)

    log_update(f"[MFN] Starting the program with the case number: {constants.CASE_NUMBER}", also_print=True)

    # Check if the tracefile is not None
    if constants.TRACEFILE_PATH:
        log_update("[MFN] Tracefile provided. Running trace analyzer.", also_print=True)

        trace_result = analyze_tracefile(constants.TRACEFILE_PATH)
        validate_tracefile_setup()

    # First run using Initial options file
    current_iter_data = run_initial_benchmark(output_folder_dir, complete_store)

    # Run trace_analyzer
    trace_result = analyze_tracefile(constants.DB_PATH + "/tracefile")

    # If the initial options file succeeds, store the options file and benchmark results, pass it to the GPT API to generate a new options file
    db_bench_args = []
    iteration_count = constants.ITERATION_COUNT
    for i in range(1, iteration_count + 1):
        current_iter_data, db_bench_args = run_gpt_optimization_iteration(
            i, complete_store, db_bench_args, fio_result, trace_result, current_iter_data, output_folder_dir
        )
        
        # Generate graphs
        generate_graphs(complete_store, output_folder_dir)
        store_diff_options_list(complete_store.diffable_options(), output_folder_dir)

    store_best_option_file(complete_store, output_folder_dir)

    generate_graphs(complete_store, output_folder_dir)
    store_diff_options_list(complete_store.diffable_options(), output_folder_dir)


if __name__ == "__main__":
    main()
