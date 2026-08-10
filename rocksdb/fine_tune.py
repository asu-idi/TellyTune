import os
import rocksdb.subprocess_manager as spm
from gpt.prompts_generator import generate_fine_tuning_options
from utils.constants import FINETUNE_ITERATION, TREE_ITERATION, OPTIONS_FILE_DIR, OUTPUT_PATH, TEST_NAME
from utils.graph import plot_line, plot_bar
from utils.utils import log_update, store_db_bench_output
from utils.metrics_man import CompleteDataStore, IterationIndex, IterationData

fine_tune_result = []


def _restore_latest_options(complete_store: CompleteDataStore):
    with open(f"{OPTIONS_FILE_DIR}", "w") as f:
        f.write(complete_store.latest_options_text())

def fine_tuning(options, iteration_count, reasoning, changed_value_dict, previous_benchmark_state, complete_store: CompleteDataStore, db_bench_args):
    log_update("-"*50, also_print=True)
    log_update("[FNT] Start fine tuning", also_print=True)

    # Try initial option from GPT
    benchmark_metrics, system_metrics, lsm_metrics, options = spm.db_bench(
        options, iteration_count, TEST_NAME, previous_benchmark_state, complete_store, db_bench_args)

    # If error, throw to SPM
    if (benchmark_metrics.error is not None) or (benchmark_metrics.data_speed is None):
        return benchmark_metrics, system_metrics, lsm_metrics, options, changed_value_dict
        # log_update("Fine tuner error! db_bench Benchmark failed!")
        # print("Fine tuner error! db_bench Benchmark failed!")
        # exit(1)
    
    # Save initial fine tuning option
    contents = os.listdir(OUTPUT_PATH)
    ini_file_count = len([f for f in contents if f.endswith(".ini")])

    output_file_dir = OUTPUT_PATH + f"/finetune-{iteration_count}"
    os.makedirs(output_file_dir, exist_ok=True)

    store_db_bench_output(output_file_dir, "0.ini",
                            benchmark_metrics, system_metrics, lsm_metrics, options, reasoning, changed_value_dict)
    plot_line(benchmark_metrics.ops_per_second,
                f"Ops Per Second - {benchmark_metrics.ops_per_sec}",
                f"{output_file_dir}/ops_per_sec_0.png")
        
    complete_store.add_record_from_parts(
        IterationIndex(iteration_count, 0),
        options, benchmark_metrics, system_metrics, lsm_metrics,
        reasoning, changed_value_dict, None, None, tag="finetune",
    )

    # Add initial options and throughput
    fine_tuning_options = [(
        options,
        benchmark_metrics,
        system_metrics,
        lsm_metrics,
        reasoning,
        changed_value_dict
    )]
    minor_counter = 1
    for iter in range(1, FINETUNE_ITERATION+1):
        log_update(f"[FNT] Fine tuning iteration {iter}", also_print=True)
        
        options, db_bench_args, reasons, changes = generate_fine_tuning_options(fine_tuning_options, db_bench_args, changed_value_dict)

        benchmark_metrics, system_metrics, lsm_metrics, options = spm.db_bench(
            options, iteration_count, TEST_NAME, previous_benchmark_state, complete_store, db_bench_args)

        # If error, hold up
        if (benchmark_metrics.error is not None) or (benchmark_metrics.data_speed is None):
            log_update(f"[FNT] Fine tune error: {output_file_dir}/{iter}-incorrect_options.ini, the error is: {benchmark_metrics.error}", also_print=True)
            
            # Save incorrect options in a file
            store_db_bench_output(output_file_dir, f"{iter}-incorrect_options.ini",
                                  benchmark_metrics, system_metrics, lsm_metrics, options, reasons, changes)
            
            # Restore previous options_file
            _restore_latest_options(complete_store)

            continue

        store_db_bench_output(output_file_dir, f"{iter}.ini",
                  benchmark_metrics, system_metrics, lsm_metrics, options, reasons, changes)
        plot_line(benchmark_metrics.ops_per_second,
                   f"Ops Per Second - {benchmark_metrics.ops_per_sec}",
                   f"{output_file_dir}/ops_per_sec_{iter}.png")

        complete_store.add_record_from_parts(
            IterationIndex(iteration_count, minor_counter),
            options, benchmark_metrics, system_metrics, lsm_metrics,
            reasons, changes, None, None, tag="finetune",
        )
        minor_counter += 1

        fine_tuning_options.append((
            options,
            benchmark_metrics,
            system_metrics,
            lsm_metrics,
            reasons,
            changes
        ))
        changed_value_dict = changes
        
    # Plot finetune ops per sec
    if len(fine_tune_result) > 1:
        fine_tune_result.append([e[1].ops_per_sec for e in fine_tuning_options])
        plot_bar(fine_tune_result, f"Finetune OpsPerSec {TEST_NAME}", f"{OUTPUT_PATH}/Finetune_OpsPerSec.png", grouped=True)

    # Choose the best options
    options, benchmark_metrics, system_metrics, lsm_metrics, _, changed_value_dict = max(fine_tuning_options, key=lambda x: x[1].ops_per_sec)

    log_update("[FNT] Fine tuning done", also_print=True)
    log_update("-"*50, also_print=True)

    return benchmark_metrics, system_metrics, lsm_metrics, options, changed_value_dict

def tree_search(options, iteration_count, reasoning, changed_value_dict, previous_benchmark_state, complete_store: CompleteDataStore, db_bench_args=None):
    if db_bench_args is None:
        db_bench_args = []
    if changed_value_dict is None:
        changed_value_dict = {}
    """Perform tree-based fine-tuning exploration and return the best discovered options."""
    log_update("-"*50, also_print=True)
    log_update("[FNT] Start tree_search", also_print=True)
    # Try initial option from GPT
    benchmark_metrics, system_metrics, lsm_metrics, options = spm.db_bench(
        options, iteration_count, TEST_NAME, previous_benchmark_state, complete_store, db_bench_args)

    # If error, throw to SPM
    if (benchmark_metrics.error is not None) or (benchmark_metrics.data_speed is None):
        return benchmark_metrics, system_metrics, lsm_metrics, options, changed_value_dict
        # log_update("Fine tuner error! db_bench Benchmark failed!")
        # print("Fine tuner error! db_bench Benchmark failed!")
        # exit(1)
    
    # Save initial fine tuning option
    contents = os.listdir(OUTPUT_PATH)
    ini_file_count = len([f for f in contents if f.endswith(".ini")])

    output_file_dir = OUTPUT_PATH + f"/finetune-{ini_file_count}"
    os.makedirs(output_file_dir, exist_ok=True)

    store_db_bench_output(output_file_dir, "0.ini",
                            benchmark_metrics, system_metrics, lsm_metrics, options, reasoning, changed_value_dict)
    plot_line(benchmark_metrics.ops_per_second,
                f"Ops Per Second - {benchmark_metrics.ops_per_sec}",
                f"{output_file_dir}/ops_per_sec_0.png")
    
    # Add initial options and throughput
    complete_store.add_record_from_parts(
        IterationIndex(iteration_count, 0),
        options, benchmark_metrics, system_metrics, lsm_metrics,
        reasoning, changed_value_dict, None, None, tag="finetune",
    )

    best_fine_tuning_options = [(
        options,
        benchmark_metrics,
        system_metrics,
        lsm_metrics,
        reasoning,
        changed_value_dict
    )]
    fine_tuning_options = []
    fine_tune_result = []
    minor_counter = 1
    for i in range(1, TREE_ITERATION+1):
        log_update(f"[FNT] Tree iteration {i}", also_print=True)
        for iter in range(1, FINETUNE_ITERATION+1):
            log_update(f"[FNT] Fine tuning iteration {iter}", also_print=True)
            
            options, db_bench_args, reasons, changes = generate_fine_tuning_options(best_fine_tuning_options, db_bench_args, best_fine_tuning_options[-1][5])

            benchmark_metrics, system_metrics, lsm_metrics, options = spm.db_bench(
                options, iteration_count, TEST_NAME, previous_benchmark_state, complete_store, db_bench_args)

            # If error, hold up
            if (benchmark_metrics.error is not None) or (benchmark_metrics.data_speed is None):
                log_update(f"[FNT] Fine tune error: {output_file_dir}/{iter}-incorrect_options.ini, the error is: {benchmark_metrics.error}", also_print=True)
                
                # Save incorrect options in a file
                store_db_bench_output(output_file_dir, f"{iter}-incorrect_options.ini",
                                    benchmark_metrics, system_metrics, lsm_metrics, options, reasons, changes)
                
                # Restore previous options_file
                _restore_latest_options(complete_store)
                
                continue

            store_db_bench_output(output_file_dir, f"{iter}.ini",
                                  benchmark_metrics, system_metrics, lsm_metrics, options, reasons, changes)
            plot_line(benchmark_metrics.ops_per_second,
                    f"Ops Per Second - {benchmark_metrics.ops_per_sec}",
                    f"{output_file_dir}/ops_per_sec_{iter}.png")
            
            complete_store.add_record_from_parts(
                IterationIndex(iteration_count, minor_counter),
                options, benchmark_metrics, system_metrics, lsm_metrics,
                reasons, changes, None, None, tag="finetune",
            )
            minor_counter += 1

            fine_tuning_options.append((
                options,
                benchmark_metrics,
                system_metrics,
                lsm_metrics,
                reasons, 
                changes
            ))
        
        # Plot finetune ops per sec
        if len(fine_tuning_options) > 1:
            fine_tune_result.append([e[1].ops_per_sec for e in fine_tuning_options])


        # Choose the best options
        options, benchmark_metrics, system_metrics, lsm_metrics, reasoning, changed_value_dict = max(
            fine_tuning_options, key=lambda x: x[1].ops_per_sec)
        
        best_fine_tuning_options = [(
        options, 
        benchmark_metrics, 
        system_metrics,
        lsm_metrics,
        reasoning,
        changed_value_dict
        )]
        
    plot_bar(fine_tune_result, f"Finetune OpsPerSec {TEST_NAME}", f"{OUTPUT_PATH}/Finetune_OpsPerSec.png", grouped=True)
    log_update("[FNT] Tree tuning done", also_print=True)
    log_update("-"*50, also_print=True)

    return best_fine_tuning_options[-1][1], best_fine_tuning_options[-1][2], best_fine_tuning_options[-1][3], best_fine_tuning_options[-1][0], best_fine_tuning_options[-1][5]

