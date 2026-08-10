import subprocess
import os
import time
from cgroup_monitor import CGroupMonitor, CGroupManager

from gpt.prompts_generator import error_correction_options_file_generation, midway_options_file_generation, dynamic_options_file_generation, generate_option_file_with_gpt
from utils.utils import log_update
from utils.constants import ERROR_CORRECTION_COUNT, RANDOM_ITERATION, FINETUNE_MODE, TEST_NAME, CASE_NUMBER, DB_BENCH_PATH, OPTIONS_FILE_DIR, NUM_ENTRIES, DURATION, SIDE_CHECKER, FIO_RESULT_PATH, DYNAMIC_OPTION_TUNING
from utils.constants import SINE_WRITE_RATE_INTERVAL_MILLISECONDS, SINE_A, SINE_B, SINE_C, SINE_D, OUTPUT_PATH, PRE_LOAD_CMD, NUM_THREADS, PRE_LOAD_DB_PATH, CGROUP_NAME, DB_PATH
from utils.metrics_man import BenchmarkMetrics, SystemMetrics, LSMMetrics, CompleteDataStore, IterationIndex, IterationData
from rocksdb.parse_metrics import parse_benchmark_metrics, parse_system_metrics, parse_lsm_metrics
from rocksdb.fine_tune import fine_tuning, tree_search
from utils.utils import store_db_bench_output
from utils.graph import plot_line
from utils.mmap_utils import add_mmap_file_to_option, create_mmap_file, write_to_mmap_file, read_from_mmap_file, create_status_mmap_file, LSMStatusMonitor
from utils.system_operations.fio_runner import get_fio_result
from utils.system_operations.get_sys_info import system_info
from trace_analyzer.analyzer import analyze_tracefile, analyze_last_n_tracefile_windows


def pre_tasks():
    """Function to perform the pre-tasks before running the db_bench"""

    # Try to delete the database if path exists 
    proc = subprocess.run(
        f'rm -rf {DB_PATH}',
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        shell=True,
        check=False
    )

    log_update("[SPM] Flushing the cache and waiting for 10 seconds", also_print=True)
    # Delay for all the current memory to be freed
    proc = subprocess.run(
        # f'sync; echo 3 > /proc/sys/vm/drop_caches',
        "/usr/local/bin/drop_caches.sh",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        shell=True,
        check=False
    )

    time.sleep(10)


def generate_db_bench_command(options, run_count, test_name, db_bench_extra_args=[]):
    """
    Generate the DB bench command

    Parameters:
    - option_file (dict): The options file to be used
    - run_count (str): The current iteration of the benchmark
    - test_name (str): The name of the test
    - db_bench_extra_args (list): Extra arguments to be passed to db_bench

    Returns:
    - list: The db_bench command
    """

    db_bench_command = [
        DB_BENCH_PATH,
        f"--db={DB_PATH}", f"--options_file={OPTIONS_FILE_DIR}",
        "--use_direct_io_for_flush_and_compaction", "--use_direct_reads", 
        "--compression_type=none", "--stats_interval_seconds=1", "--histogram", 
        f"--dynamic_options_file=/tmp/mmap_file.mmap",
        f"--status_file=/tmp/status_mmap_file.mmap",
        f"--threads={NUM_THREADS}", f"--trace_file={DB_PATH}/tracefile",
        f"--num={NUM_ENTRIES}"
    ]

    # Preload phase - Only needed for some tests - Theoritically, mentioning test name should not be needed
    # However, I trust I will forget this in the future and this will act as a secondary measure
    if test_name == "readrandom" or test_name == "mixgraph" or test_name == "tracefile" or test_name == "jsonconfigured_exist_db":
        if PRE_LOAD_DB_PATH != "":
            log_update("[SPM] Running Pre-load command", also_print=True)
            tmp_runner_rm = ["rm", "-rf", DB_PATH]
            tmp_proc_rm = subprocess.run(tmp_runner_rm, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
            tmp_runner = ["cp", "-r", PRE_LOAD_DB_PATH, DB_PATH]
            tmp_proc = subprocess.run(tmp_runner, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)

    if test_name == "fillrandom":
        db_bench_command.append("--benchmarks=fillrandom")
    elif test_name == "readrandomwriterandom":
        db_bench_command.append("--benchmarks=readrandomwriterandom")
    elif test_name == "readrandom":
        if PRE_LOAD_DB_PATH == "":
            log_update("[SPM] Running fillrandom to load the database", also_print=True)
            tmp_runner = db_bench_command[:-2] + ["--num=50000000", "--benchmarks=fillrandom", "--max_background_jobs=8"]
            tmp_proc = subprocess.run(tmp_runner, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
        new_db_bench = db_bench_command + ["--benchmarks=readrandom", "--use_existing_db", "--reads=5000000"]
        db_bench_command = new_db_bench
    elif test_name == "mixgraph":
        if PRE_LOAD_DB_PATH == "":
            log_update("[SPM] Running fillrandom to load the database", also_print=True)
            tmp_runner = db_bench_command[:-2] + ["--num=50000000", "--benchmarks=fillrandom", "--key_size=48", "--value_size=43"]
            tmp_proc = subprocess.run(tmp_runner, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
        db_bench_command += ["--benchmarks=mixgraph", "--use_existing_db",
                             "--mix_get_ratio=0.83", "--mix_put_ratio=0.14", "--mix_seek_ratio=0.03", "--key_size=48",
                             f"--sine_write_rate_interval_milliseconds={SINE_WRITE_RATE_INTERVAL_MILLISECONDS}", "--sine_mix_rate", 
                             f"--sine_a={SINE_A}", f"--sine_b={SINE_B}", f"--sine_c={SINE_C}", f"--sine_d={SINE_D}"]
    elif test_name == "readwhilewriting":
        db_bench_command.append("--benchmarks=readwhilewriting")
    elif test_name == "sinetest":
        db_bench_command += [
            "--benchmarks=fillrandom", "--sine_write_rate=true",
            f"--sine_write_rate_interval_milliseconds={SINE_WRITE_RATE_INTERVAL_MILLISECONDS}",
            f"--sine_a={SINE_A}", f"--sine_b={SINE_B}", f"--sine_c={SINE_C}", f"--sine_d={SINE_D}",
        ]
    elif test_name == "jsonconfigured_exist_db":
        db_bench_command += [
            "--benchmarks=jsonconfigured", "--use_existing_db",
            f"--json_file_path={os.path.join(os.path.dirname(__file__), '../benchy.json')}"
        ]
    elif test_name == "jsonconfigured":
        db_bench_command += [
            "--benchmarks=jsonconfigured", 
            f"--json_file_path={os.path.join(os.path.dirname(__file__), '../benchy.json')}"
        ]
    elif test_name == "tracefile":
        if PRE_LOAD_CMD != "" and PRE_LOAD_DB_PATH == "":
            tmp_runner = PRE_LOAD_CMD.split(" ")
            tmp_proc = subprocess.run(tmp_runner, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
        db_bench_command[:-1] += [
            "--benchmarks=jsonconfigured", "--use_existing_db",
            f"--json_file_path={os.path.join(OUTPUT_PATH, 'trace_model.json')}"
        ]
    else:
        print(f"[SPM] Test name {test_name} not recognized")
        exit(1)

    db_bench_command += db_bench_extra_args

    return db_bench_command


def parse_outputs(raw_output, monitor_stats, cpu_quota, mem_quota):
    """
    Parse benchmark, system, and LSM metrics from raw outputs.
    """
    
    benchmark_metrics = parse_benchmark_metrics(raw_output)
    if benchmark_metrics.error is not None:
        return benchmark_metrics, SystemMetrics(), LSMMetrics()

    ops_per_sec_len = len(benchmark_metrics.ops_per_second.values)
    system_metrics = parse_system_metrics(raw_output, monitor_stats, ops_per_sec_len, cpu_quota, mem_quota)
    lsm_metrics = parse_lsm_metrics(raw_output, monitor_stats, ops_per_sec_len)

    return benchmark_metrics, system_metrics, lsm_metrics


def db_bench(options, run_count, test_name, previous_benchmark_state, complete_store: CompleteDataStore, db_bench_args=[], bm_iter=0, iteration_index: IterationIndex = None):
    """
    Store the options in a file
    Do the benchmark

    Parameters:
    - options (str): The options content to be used
    - run_count (str): The current iteration of the benchmark

    Returns:
    - BenchmarkMetrics containing parsed benchmark output
    - SystemMetrics containing parsed system monitor statistics
    - options (str): potentially updated options content
    """
    global proc_out
    with open(f"{OPTIONS_FILE_DIR}", "w") as f:
        f.write(options)

    # Perform pre-tasks to reset the environment
    pre_tasks()
    command = generate_db_bench_command(options, run_count, test_name, db_bench_args)

    # Create dynamic option file
    lsm_monitor = LSMStatusMonitor()
    create_mmap_file()
    create_status_mmap_file()

    log_update(f"[SPM] Executing db_bench with command: {' '.join(command)}", also_print=False)

    if SIDE_CHECKER and previous_benchmark_state != None:
        cgm = CGroupManager(CGROUP_NAME, helper_script=os.path.abspath("/usr/local/bin/cgroup_helper.sh"))
        cgroup_monitor = CGroupMonitor(CGROUP_NAME)

        lsm_monitor.start()
        
        if DYNAMIC_OPTION_TUNING:
            saved_optionfile = complete_store.latest_options_text()

        start_time = time.time()
        cgroup_monitor.start_monitor()
        output_file_path = f"{OUTPUT_PATH}/db_bench_output/runout_{run_count}.log"
        os.makedirs(f"{OUTPUT_PATH}/db_bench_output/", exist_ok=True)

        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True) as proc_out:
            cgm.add_process(proc_out.pid, sudo=True)

            output = ""
            first_check_interval = 60
            query_dict_previous = {}
            first_check_flag = False
            last_check_time = start_time

            # db.h: L1412
            # dynamic options update is a heavy process that is (weirdly) foreground. 
            # So, we need to make this an infrequent call.
            check_interval = 20

            for line in proc_out.stdout:
                output += line
                elapsed_time = time.time() - start_time

                with open(output_file_path, 'a') as output_file:
                    output_file.write(line)

                # Check if we've exceeded the DURATION timeout
                if elapsed_time >= DURATION:
                    log_update(f"[SPM] Timeout reached ({DURATION}s), terminating db_bench process", also_print=True)
                    proc_out.terminate()
                    try:
                        proc_out.wait(timeout=5)  # Give it 5 seconds to terminate gracefully
                    except subprocess.TimeoutExpired:
                        log_update("[SPM] Process didn't terminate gracefully, killing it", also_print=True)
                        proc_out.kill()
                        proc_out.wait()
                    break

                # Read based workloads need additional time to build the cache
                # This will effectively provide a small window for the throughput to stabilize
                if first_check_flag == False:
                    if (elapsed_time <= first_check_interval):
                        continue
                    else:
                        first_check_flag = True

                # Throttle dynamic checks to once per check_interval seconds
                if (time.time() - last_check_time) < check_interval:
                    continue

                lsm_monitor.maybe_record()

                if "ops/second" in line:
                    # 2025/12/31-00:36:25  ... thread 2: (46000,46000) ops and (45906.9,45906.9) ops/second in (1.002028,1.002028) seconds
                    current_avg_throughput = (float(line.split("(")[2].split(",")[1].split(")")[0]))*NUM_THREADS
                    current_timestamp = int(float(line.split("(")[3].split(",")[1].split(")")[0]))

                    if current_timestamp in previous_benchmark_state.ops_per_second.values:
                        previous_throughput = float(previous_benchmark_state.ops_per_second.values[current_timestamp])
                    else:
                        previous_throughput = float(previous_benchmark_state.ops_per_sec)

                    # Active flagger monitoring throughput
                    if (current_avg_throughput < .9 * previous_throughput) and (bm_iter < 3):
                        print("[SQU] Throughput decreased, resetting the benchmark")
                        log_update(f"[SQU] Throughput decreased {previous_throughput}->{current_avg_throughput}, resetting the benchmark")

                        op = cgroup_monitor.stop_monitor()
                        avg_cpu_used = op["average_cpu_usage_percent"]
                        avg_mem_used = op["average_memory_usage_percent"]

                        proc_out.kill()

                        fio_result = get_fio_result(FIO_RESULT_PATH)
                        device_info = system_info(fio_result)
                        trace_result = analyze_tracefile(DB_PATH + "/tracefile")

                        new_options, db_bench_args, _, _ = midway_options_file_generation(options, db_bench_args, device_info, trace_result, complete_store)
                        benchmark_metrics, system_metrics, lsm_metrics, options = db_bench(new_options, run_count, test_name, previous_benchmark_state, complete_store, db_bench_args, bm_iter+1, iteration_index)

                        log_update("[SPM] Finished running db_bench")
                        return benchmark_metrics, system_metrics, lsm_metrics, options

                    # Dynamic Option Tuning
                    # To Do: Additional condition to check workload shift
                    if DYNAMIC_OPTION_TUNING:
                        dynamic_needed = False

                        fio_result = get_fio_result(FIO_RESULT_PATH)
                        device_info = system_info(fio_result)

                        # Information from the last 20 seconds
                        op = cgroup_monitor.get_last_n_stats(check_interval)
                        avg_cpu_used = op["average_cpu_usage_percent"]
                        avg_mem_used = op["average_memory_usage_percent"]

                        rocksdb_data = read_from_mmap_file()
                        trace_result, query_dict = analyze_last_n_tracefile_windows(DB_PATH + "/tracefile", check_interval//10, True)

                        # Different situations when dynamic option tuning is needed
                        if current_avg_throughput < 0.6 * float(previous_benchmark_state.ops_per_second[current_timestamp]):
                            dynamic_needed = True
                            print("[SQU] Throughput dropped more than 40%")
                        elif avg_cpu_used < 70:
                            dynamic_needed = True
                            print("[SQU] CPU usage is less than 70%")
                        elif avg_mem_used < 70:
                            dynamic_needed = True
                            print("[SQU] Memory usage is less than 70%")
                        elif not query_dict_previous:
                            dynamic_needed = False
                            print("[SQU] Query dictionary is empty")
                        # Check Put for shift of +/- 10%
                        elif query_dict_previous["Put"] < 0.9 * query_dict["Put"] or query_dict_previous["Put"] > 1.1 * query_dict["Put"]:
                            dynamic_needed = True

                        query_dict_previous = query_dict

                        if dynamic_needed == True:
                            log_update("[SQU] Dynamic option tuning is enabled and now running", also_print=True)

                            new_options, _, _, _ = dynamic_options_file_generation(db_bench_args, device_info, trace_result, complete_store, rocksdb_data)

                            saved_optionfile = new_options
                            write_to_mmap_file(new_options)
                else:
                    log_update("[SQU] No throughput found in the output", also_print=True)

                # Advance the throttling timer without affecting the overall timeout clock
                last_check_time = time.time()

        print("[SPM] Finished running db_bench")
        print("----------------------------------------------------------------------------")

        op = cgroup_monitor.stop_monitor(info_level=1)
        op["lsm_status"] = lsm_monitor.stop()
        cpu_quota = cgroup_monitor.get_cpu_limit()
        mem_quota = cgroup_monitor.get_memory_limit()
        benchmark_metrics, system_metrics, lsm_metrics = parse_outputs(output, op, cpu_quota, mem_quota)

        if DYNAMIC_OPTION_TUNING:
            options = add_mmap_file_to_option(options, saved_optionfile)

        return benchmark_metrics, system_metrics, lsm_metrics, options
    
    else:

        cgm = CGroupManager(CGROUP_NAME, helper_script=os.path.abspath("/usr/local/bin/cgroup_helper.sh"))
        cgm.create_cgroup()
        cgm.set_cpu_limit(4)
        cgm.set_memory_limit(4*1024*1024*1024)
        cgm.set_memory_swap_limit(8*1024*1024*1024)

        cgroup_monitor = CGroupMonitor(CGROUP_NAME)
        cgroup_monitor.start_monitor()
        lsm_monitor.start()

        output_file_path = f"{OUTPUT_PATH}/db_bench_output/runout_{run_count}.log"
        os.makedirs(f"{OUTPUT_PATH}/db_bench_output/", exist_ok=True)
        start_time = time.time()
        output = ""

        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True) as proc_out:
            cgm.add_process(proc_out.pid, sudo=True)
            
            for line in proc_out.stdout:
                with open(output_file_path, 'a') as output_file:
                    output += line
                    output_file.write(line)

                lsm_monitor.maybe_record()

                # Wait for process to complete or timeout
                elapsed_time = time.time() - start_time
                if elapsed_time > DURATION:
                    log_update(f"[SPM] Timeout reached ({DURATION}s), terminating db_bench process", also_print=True)
                    proc_out.terminate()
                    try:
                        proc_out.wait(timeout=5)  # Give it 5 seconds to terminate gracefully
                    except subprocess.TimeoutExpired:
                        log_update("[SPM] Process didn't terminate gracefully, killing it", also_print=True)
                        proc_out.kill()
                        proc_out.wait()

        op = cgroup_monitor.stop_monitor(info_level=1)
        op["lsm_status"] = lsm_monitor.stop()
        cpu_quota = cgroup_monitor.get_cpu_limit()
        mem_quota = cgroup_monitor.get_memory_limit()
        benchmark_metrics, system_metrics, lsm_metrics = parse_outputs(output, op, cpu_quota, mem_quota)

        print("[SPM] Finished running db_bench")
        print("---------------------------------------------------------------------------")
        
        return benchmark_metrics, system_metrics, lsm_metrics, options


def benchmark(options, output_file_dir, reasoning, changed_value_dict, iteration_index: IterationIndex, previous_benchmark_state, complete_store: CompleteDataStore, db_bench_args, bm_iter=0):
    """
    Run db_bench with the given options, push raw output into BenchmarkMetrics, and persist results.
    """
    if previous_benchmark_state is None:
        benchmark_metrics, system_metrics, lsm_metrics, options = db_bench(
            options, iteration_index.major, TEST_NAME, None, complete_store, db_bench_args, bm_iter, iteration_index)
    else:
        if FINETUNE_MODE == "TreeSearch":
            benchmark_metrics, system_metrics, lsm_metrics, options, changed_value_dict = tree_search(
                options, iteration_index.major, reasoning, changed_value_dict, previous_benchmark_state, complete_store, db_bench_args)
        elif FINETUNE_MODE == "FineSearch":
            benchmark_metrics, system_metrics, lsm_metrics, options, changed_value_dict = fine_tuning(
                options, iteration_index.major, reasoning, changed_value_dict, previous_benchmark_state, complete_store, db_bench_args)
        elif FINETUNE_MODE == "RandomSearch":
            results = []
            for iter in range(RANDOM_ITERATION):
                candidate_state, candidate_sys_metrics, candidate_lsm_metrics, candidate_options = db_bench(
                    options, iteration_index.major, TEST_NAME,
                    previous_benchmark_state, complete_store, db_bench_args
                )
                if candidate_state.ops_per_sec is not None:
                    results.append((candidate_state, candidate_sys_metrics, candidate_lsm_metrics, candidate_options))

            best_result = max(results, key=lambda x: x[0].ops_per_sec) if results else None
            if best_result:
                benchmark_metrics, system_metrics, lsm_metrics, options = best_result
            else:
                benchmark_metrics, system_metrics, lsm_metrics, options = BenchmarkMetrics(raw_output="", error="RandomSearch produced no results"), SystemMetrics(), LSMMetrics(), options
        else:
            benchmark_metrics, system_metrics, lsm_metrics, options = db_bench(
                options, iteration_index.major, TEST_NAME, previous_benchmark_state, complete_store, db_bench_args)

    contents = os.listdir(output_file_dir)
    ini_file_count = len([f for f in contents if f.endswith(".ini")])

    if benchmark_metrics.error is not None:
        is_error = True
        log_update(f"[SPM] Benchmark failed, the error is: {benchmark_metrics.error}", also_print=True)
        store_db_bench_output(output_file_dir, f"{ini_file_count}-incorrect_options.ini",
                      benchmark_metrics, system_metrics, lsm_metrics, options, reasoning, changed_value_dict)
        with open(f"{OPTIONS_FILE_DIR}", "w") as f:
            f.write(complete_store.latest_options_text())

        if bm_iter < ERROR_CORRECTION_COUNT:
            log_update(f"[SPM] Retrying the benchmark with error correction {bm_iter+1}/{ERROR_CORRECTION_COUNT}", also_print=True)
            new_options, db_bench_args, reasoning, changed_value_dict = error_correction_options_file_generation(options, db_bench_args, reasoning, changed_value_dict, benchmark_metrics.error, bm_iter)
            return benchmark(new_options, output_file_dir, reasoning, changed_value_dict, IterationIndex(iteration_index.major, bm_iter + 1), previous_benchmark_state, complete_store, db_bench_args, bm_iter+1)

    elif benchmark_metrics.data_speed is None:
        is_error = True
        log_update("[SPM] Benchmark failed, the error is: Data speed is None. Check DB save path", also_print=True)
        # Save incorrect options in a file
        store_db_bench_output(output_file_dir, f"{ini_file_count}-incorrect_options.ini",
                      benchmark_metrics, system_metrics, lsm_metrics, options, reasoning, changed_value_dict)
        with open(f"{OPTIONS_FILE_DIR}", "w") as f:
            f.write(complete_store.latest_options_text())

        if bm_iter < ERROR_CORRECTION_COUNT:
            log_update(f"[SPM] Retrying the benchmark with error correction {bm_iter+1}/{ERROR_CORRECTION_COUNT}", also_print=True)
            new_options, db_bench_args, reasoning, changed_value_dict = error_correction_options_file_generation(options, db_bench_args, reasoning, changed_value_dict, benchmark_metrics.error, bm_iter)
            return benchmark(new_options, output_file_dir, reasoning, changed_value_dict, IterationIndex(iteration_index.major, bm_iter + 1), previous_benchmark_state, complete_store, db_bench_args, bm_iter+1)

    else:
        is_error = False
        store_db_bench_output(output_file_dir, f"{ini_file_count}.ini",
              benchmark_metrics, system_metrics, lsm_metrics, options, reasoning, changed_value_dict)
        plot_line(benchmark_metrics.ops_per_second,
                  f"Ops Per Second - {benchmark_metrics.ops_per_sec}",
                  f"{output_file_dir}/ops_per_sec_{ini_file_count}.png")
        log_update(f"[SPM] Latest result: {benchmark_metrics.ops_per_sec} ops/sec.", also_print=True)
        avg_cpu_usage = system_metrics.average_cpu_usage
        avg_mem_usage = system_metrics.average_memory_usage
        log_update(
            f"[SPM] Avg CPU and Memory usage: {avg_cpu_usage if avg_cpu_usage is not None else 'N/A'}% and {avg_mem_usage if avg_mem_usage is not None else 'N/A'}%",
            also_print=True,
        )

        # Record minor iterations (e.g., retries) without duplicating main loop inserts

    payload_tag = "retry" if bm_iter > 0 else "iteration"
    payload = IterationData(
        options_text=options,
        benchmark_metrics=benchmark_metrics,
        system_metrics=system_metrics,
        lsm_metrics=lsm_metrics,
        reasoning=reasoning,
        changed_values=changed_value_dict,
        parsed_options=None,
        db_bench_args=db_bench_args,
        tag=payload_tag,
    )

    if not is_error and (bm_iter > 0 or iteration_index.minor > 0):
        complete_store.add_record(iteration_index, payload)

    return is_error, payload
