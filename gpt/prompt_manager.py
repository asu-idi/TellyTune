"""
Unified Prompt Manager for LLM Auto-Tuning

This module provides a single interface for generating all prompts using Jinja2 templates and YAML configuration.
It replaces the complex prompt generation logic from content_generator.py, fine_tuning_prompt.py, and prompts_generator.py
with a clean, maintainable template-based approach.
"""

import os
import re
import yaml
import configparser
from typing import List, Tuple
from difflib import Differ
from jinja2 import Template

from options_files.ops_options_file import parse_db_bench_args_to_dict
from utils.filter import DB_BENCH_ARGS
from utils.constants import ABSTRACTION, VERSION
from utils.metrics_man import BenchmarkMetrics, LSMMetrics, SystemMetrics, CompleteDataStore, IterationData

PROMPTTEMPLATES = {}

def _load_templates():
    """Load all YAML template configurations."""
    template_files = ['tuning.yaml', 'fine_tuning.yaml', 'realtime_tuning.yaml', 'utilities.yaml']

    for template_file in template_files:
        template_path = os.path.join(os.path.dirname(__file__), 'templates', template_file)

        with open(template_path, 'r') as f:
            template_name = template_file.replace('.yaml', '')
            PROMPTTEMPLATES[template_name] = yaml.safe_load(f)

def generate_benchmark_info(benchmark_result: BenchmarkMetrics, system_metrics: SystemMetrics = None, lsm_metrics: LSMMetrics = None) -> str:
    """Generate benchmark information string using benchmark and system metrics."""
    template = Template(PROMPTTEMPLATES['utilities']['benchmark']['info_format'])
    avg_cpu = system_metrics.average_cpu_usage if system_metrics else -1.0
    avg_mem = system_metrics.average_memory_usage if system_metrics else -1.0

    avg_l0 = lsm_metrics.average_l0_file_count if lsm_metrics else None
    avg_running = lsm_metrics.average_running_compactions if lsm_metrics else None
    avg_pending = lsm_metrics.average_pending_compactions if lsm_metrics else None

    return template.render(
        data_speed=benchmark_result.data_speed,
        data_speed_unit=benchmark_result.data_speed_unit or "ops/sec",
        ops_per_sec=benchmark_result.ops_per_sec,
        average_cpu_used=avg_cpu,
        average_mem_used=avg_mem,
        average_l0_file_count=avg_l0,
        average_running_compactions=avg_running,
        average_pending_compactions=avg_pending,
    )

def create_db_bench_content(db_bench_args: str) -> str:
    """Create DB bench arguments content. Used in multiple places."""
    template = Template(PROMPTTEMPLATES['tuning']['user']['db_bench_args'])

    args_dict = {key: "-1" for key in DB_BENCH_ARGS}
    args_dict.update(parse_db_bench_args_to_dict(db_bench_args))

    return template.render(db_bench_args=args_dict)

def compute_file_diff(file1: str, file2: str) -> str:
    """Compute differences between two configuration files."""
    pattern = re.compile(r'\s*([^=\s]+)\s*=\s*([^=\s]+)\s*')

    file1_lines = [f"{k} = {v}" for k, v in pattern.findall(file1)]
    file2_lines = [f"{k} = {v}" for k, v in pattern.findall(file2)]

    differ = Differ()
    diff = list(differ.compare(file1_lines, file2_lines))

    added_lines = [line[2:] for line in diff if line.startswith('+')]
    return '\n'.join(added_lines)

def extract_mutable_options(options_file: str, mutable_options: List[str]) -> dict:
    """Extract mutable options from options file."""
    values = {}
    for line in options_file.split('\n'):
        for var in mutable_options:
            pattern = rf'\b{var}\b\s*=\s*(\S+)'
            match = re.search(pattern, line)
            if match:
                values[var] = match.group(1)
    return values

def generate_system_content(device_information: str, trace_result: str) -> str:
    """Generate system content for tuning prompts."""

    template_key = 'abstraction' if ABSTRACTION else 'rocksdb'
    template_str = PROMPTTEMPLATES['tuning']['system'][template_key]
    template = Template(template_str)

    return template.render(
        device_information=device_information,
        trace_result=trace_result,
        version=VERSION
    )

def generate_tuning_prompt(case: int, complete_store: CompleteDataStore, 
                          db_bench_args: str, device_information: str, trace_result: str) -> Tuple[str, List[str]]:
    """Generate prompts for general tuning cases (1-4)."""

    history = list(complete_store.ordered_outputs())
    system_content = generate_system_content(device_information, trace_result)
    user_contents = []
    latest = history[-1]
    average_cpu_used = latest.system_metrics.average_cpu_usage
    average_mem_used = latest.system_metrics.average_memory_usage

    if case == 1:
        # Case 1: Provide full options file
        previous_option_file = latest.options_text

        template_str = PROMPTTEMPLATES['tuning']['user']['case_1']
        template = Template(template_str)

        user_content = template.render(
            previous_option_files=history,
            chunk_string=previous_option_file,
            average_cpu_used=average_cpu_used,
            average_mem_used=average_mem_used,
            generate_benchmark_info=generate_benchmark_info
        )
        user_contents.append(user_content)

        # Add generation instruction
        instruction_template = Template(PROMPTTEMPLATES['tuning']['user']['case_1_generation_instruction'])
        user_contents.append(instruction_template.render())

        # Add DB bench args
        user_contents.append(create_db_bench_content(db_bench_args))

    elif case == 2:
        # Case 2: Chunk options file into smaller parts
        previous_option_file = latest.options_text

        # Parse and chunk the options file
        pattern = re.compile(r'\s*([^=\s]+)\s*=\s*([^=\s]+)\s*')
        key_value_pairs = {match.group(1): match.group(2) for match in pattern.finditer(previous_option_file)}
        key_value_pairs = {k: v for k, v in key_value_pairs.items() 
                           if k.lower() not in {'rocksdb_version', 'options_file_version'}}

        pairs_per_chunk = 20
        chunks = [list(key_value_pairs.items())[i:i + pairs_per_chunk]
                  for i in range(0, len(key_value_pairs), pairs_per_chunk)]

        for index, chunk in enumerate(chunks):
            chunk_string = '\n'.join([f"{key}: {value}" for key, value in chunk])

            template_str = PROMPTTEMPLATES['tuning']['user']['case_2']
            template = Template(template_str)

            user_content = template.render(
                previous_option_files=history,
                chunk_string=chunk_string,
                average_cpu_used=average_cpu_used,
                average_mem_used=average_mem_used,
                generate_benchmark_info=generate_benchmark_info
            )
            user_contents.append(user_content)

            # Add generation instruction
            instruction_template = Template(PROMPTTEMPLATES['tuning']['user']['case_2_generation_instruction'])
            user_contents.append(instruction_template.render())

            if index == 0:
                user_contents.append(create_db_bench_content(db_bench_args))

    elif case == 3:
        # Case 3: Provide diffs between last two options files
        diff_result = ""
        if len(history) > 1:
            file1 = history[-1].options_text
            file2 = history[-2].options_text
            diff_result = compute_file_diff(file1, file2)

        template_str = PROMPTTEMPLATES['tuning']['user']['case_3']
        template = Template(template_str)

        user_content = template.render(
            previous_option_files=history,
            diff_result=diff_result,
            average_cpu_used=average_cpu_used,
            average_mem_used=average_mem_used,
            generate_benchmark_info=generate_benchmark_info
        )
        user_contents.append(user_content)

        # Add generation instruction
        instruction_template = Template(PROMPTTEMPLATES['tuning']['user']['case_3_generation_instruction'])
        user_contents.append(instruction_template.render())

        # Add DB bench args
        user_contents.append(create_db_bench_content(db_bench_args))

    elif case == 4:
        # Case 4: Provide resource usage categorized options
        previous_option_file1 = latest.options_text
        config = configparser.ConfigParser()
        config.read_string(previous_option_file1)

        resource_usage = PROMPTTEMPLATES['utilities']['resource_categories']
        categorized_parameters = {category: {} for category in resource_usage}

        for section in config.sections():
            for key, value in config.items(section):
                for category, params in resource_usage.items():
                    if key in params:
                        categorized_parameters[category][key] = value

        template_str = PROMPTTEMPLATES['tuning']['user']['case_4']
        template = Template(template_str)

        user_contents = [template.render(categorized_parameters=categorized_parameters)]

    return system_content, user_contents

def generate_fine_tuning_prompt(fine_tuning_options: List[Tuple], 
                               changed_value_dict: dict, device_info: str, 
                               trace_result: str) -> Tuple[str, List[str], List[str]]:
    """Generate prompts for fine-tuning."""
    # System content
    template_key = 'abstraction' if ABSTRACTION else 'rocksdb'
    system_template = Template(PROMPTTEMPLATES['fine_tuning']['system'][template_key])
    system_content = system_template.render()

    user_contents = []
    assistant_contents = []

    # Initial request
    benchmark_line = generate_benchmark_info(
        fine_tuning_options[0][1],
        fine_tuning_options[0][2],
        fine_tuning_options[0][3],
    )
    options_string = "\n".join(f"{k}={v}" for k, v in changed_value_dict.items())

    template_key = 'abstraction' if ABSTRACTION else 'rocksdb'
    initial_template = Template(PROMPTTEMPLATES['fine_tuning']['user']['initial_request'][template_key])

    initial_content = initial_template.render(
        device_info=device_info,
        trace_result=trace_result,
        benchmark_line=benchmark_line,
        options_string=options_string
    )
    user_contents.append(initial_content)

    # Generate iteration feedback
    for i in range(1, len(fine_tuning_options)):
        _, bench_res, system_res, lsm_res, reason, change = fine_tuning_options[i]
        _, prev_bench_res, _, _, _, _ = fine_tuning_options[i-1]

        benchmark_line = generate_benchmark_info(
            bench_res,
            system_res,
            lsm_res,
        )

        if len(change.items()) > 0:
            options_string = "\n".join(f"{k}={v}" for k, v in change.items())
        else:
            options_string = "\n".join(k for k in changed_value_dict.keys())

        # Assistant response
        assistant_template = Template(PROMPTTEMPLATES['fine_tuning']['assistant']['response'])
        assistant_content = assistant_template.render(
            reason=reason,
            options_string=options_string
        )
        assistant_contents.append(assistant_content)

        # User feedback
        bench_ops = bench_res.ops_per_sec or 0
        prev_ops = prev_bench_res.ops_per_sec or 0
        improved = bench_ops > prev_ops
        feedback_template = Template(PROMPTTEMPLATES['fine_tuning']['user']['iteration_feedback'])
        feedback_content = feedback_template.render(
            benchmark_line=benchmark_line,
            improved=improved
        )
        user_contents.append(feedback_content)

    return system_content, user_contents, assistant_contents

def generate_midway_prompt(complete_store: CompleteDataStore, current_options: str, device_information: str) -> Tuple[str, List[str]]:
    """Generate prompt for midway options file generation."""
    # System content
    system_template = Template(PROMPTTEMPLATES['realtime_tuning']['system']['base'])
    system_content = system_template.render(
        device_information=device_information,
        policy_examples=PROMPTTEMPLATES['realtime_tuning']['policy_examples']
    )

    # Compute differences
    history = list(complete_store.ordered_outputs())
    previous_options_file = history[-1].options_text
    diff_result = compute_file_diff(current_options, previous_options_file)

    # User content
    user_template = Template(PROMPTTEMPLATES['realtime_tuning']['user']['midway_generation'])
    current_throughput = history[-1].benchmark_metrics.ops_per_sec
    previous_throughput = history[-2].benchmark_metrics.ops_per_sec if len(history) > 1 else current_throughput
    latest_system = history[-1].system_metrics

    user_content = user_template.render(
        previous_options_file=previous_options_file,
        previous_throughput=previous_throughput,
        diff_result=diff_result,
        current_throughput=current_throughput,
        avg_cpu_used=latest_system.average_cpu_usage,
        avg_mem_used=latest_system.average_memory_usage
    )

    return system_content, [user_content]

def generate_dynamic_prompt(complete_store: CompleteDataStore, trace_result: str,
                           rocksdb_data: Tuple, device_information: str) -> Tuple[str, List[str]]:
    """Generate prompt for dynamic options file generation using metrics from the manager."""
    # System content
    system_template = Template(PROMPTTEMPLATES['realtime_tuning']['system']['base'])
    system_content = system_template.render(
        device_information=device_information,
        policy_examples=PROMPTTEMPLATES['realtime_tuning']['policy_examples']
    )

    # Prepare data for template
    mutable_options = PROMPTTEMPLATES['realtime_tuning']['mutable_db_options']

    history = list(complete_store.ordered_outputs())

    # Format previous options files
    formatted_previous_files = []
    for opt_file in history[-3:-1]:
        values = extract_mutable_options(opt_file.options_text, mutable_options)
        formatted_options = "\n".join(f"{var} = {val}" for var, val in values.items())
        bench_metrics = opt_file.benchmark_metrics
        ops_per_sec_val = bench_metrics.ops_per_sec
        formatted_previous_files.append({
            'formatted_options': formatted_options,
            'ops_per_sec': bench_metrics.ops_per_sec
        })

    # Current options
    current_options_file = history[-1]
    previous_options = extract_mutable_options(current_options_file.options_text, mutable_options)

    # Determine if performance improved
    improved = False
    current_throughput = current_options_file.benchmark_metrics.ops_per_sec
    previous_throughput = 0

    if len(history) > 1:
        previous_throughput = history[-2].benchmark_metrics.ops_per_sec
        improved = current_throughput > previous_throughput

    latest_system = current_options_file.system_metrics

    # Generate user content
    user_template = Template(PROMPTTEMPLATES['realtime_tuning']['user']['dynamic_generation'])
    user_content = user_template.render(
        previous_options_files=formatted_previous_files,
        trace_result=trace_result,
        rocksdb_data={
            'l0_size': rocksdb_data[0],
            'running_compactions': rocksdb_data[1],
            'pending_compactions': rocksdb_data[2]
        },
        avg_cpu_used=latest_system.average_cpu_usage,
        avg_mem_used=latest_system.average_memory_usage,
        previous_options=previous_options,
        current_throughput=current_throughput,
        previous_throughput=previous_throughput,
        improved=improved
    )

    return system_content, [user_content]

def generate_error_correction_prompt(error_options: str, db_bench_args: str, 
                                    error_reason: str) -> Tuple[str, List[str]]:
    """Generate prompt for error correction."""
    system_template = Template(PROMPTTEMPLATES['realtime_tuning']['system']['base'])
    system_content = system_template.render(
        device_information="",  # Not needed for error correction
        policy_examples=""      # Not needed for error correction
    ).replace("Direct IO will always be used. Additionally, compression type is set to none always. Respond with the the reasoning first, then show the options in original format.The Device information is: .", 
             f"Only provide options files for rocksdb version {VERSION}. Enclose the new options in ```")

    # Format DB bench args
    args_dict = parse_db_bench_args_to_dict(db_bench_args)
    db_bench_args_formatted = "\n".join(f"{key}={value}" for key, value in args_dict.items())

    user_template = Template(PROMPTTEMPLATES['realtime_tuning']['user']['error_correction'])
    user_content = user_template.render(
        db_bench_args_formatted=db_bench_args_formatted,
        error_options=error_options,
        error_reason=error_reason
    )

    return system_content, [user_content]

# Initialize templates when module is imported
_load_templates()