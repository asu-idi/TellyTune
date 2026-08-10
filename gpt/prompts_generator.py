"""
Clean, direct prompt generation using PromptManager.

This module provides all prompt generation functionality using the template-based system.
All functions directly use the PromptManager without unnecessary wrapper layers.
"""

from gpt.prompt_manager import (
    generate_tuning_prompt, generate_midway_prompt,
    generate_dynamic_prompt, generate_error_correction_prompt, 
    generate_fine_tuning_prompt, create_db_bench_content
)
from gpt.gpt_request import request_gpt
from options_files.ops_options_file import cleanup_options_file
from abstraction.abstraction import convert_options_to_randomdb, convert_dicts_to_randomdb
from utils.constants import ABSTRACTION, FIO_RESULT_PATH, DB_PATH, CASE_NUMBER
from utils.utils import log_update
from trace_analyzer.analyzer import analyze_tracefile
from utils.system_operations.fio_runner import get_fio_result
from utils.system_operations.get_sys_info import system_info
from utils.metrics_man import CompleteDataStore


def generate_option_file_with_gpt(complete_store: CompleteDataStore, db_bench_args, device_information, trace_result, temperature=0.4):
    """Generate an options file for RocksDB using direct PromptManager calls."""

    case = CASE_NUMBER
    if case not in [1, 2, 3, 4]:
        raise ValueError(f"Invalid case: {case}")

    log_update(f"[OG] Generating options file for case {case}", also_print=True)
    system_content, user_contents = generate_tuning_prompt(
        case, complete_store, db_bench_args, device_information, trace_result)

    # Case 4 needs special handling (since multiple LLM calls)
    if case == 4:
        clean_options_file = ""
        reasoning = ""
        changed_value_dict = {}

        for index, chunk_content in enumerate(user_contents):
            chunk_user_contents = [chunk_content, "Based on these information generate a new file (but only give the changed value) to improve my database performance. Enclose the new options file in ```."]

            if index == 0:
                chunk_user_contents.extend([create_db_bench_content(db_bench_args)])

            matches = request_gpt(system_content, chunk_user_contents, None, temperature)
            if matches is not None:
                chunk_clean_options, changed_dict_part, db_bench_args = cleanup_options_file(matches.group(2), db_bench_args)
                clean_options_file += chunk_clean_options
                reasoning += matches.group(1) + matches.group(3)
                changed_value_dict.update(changed_dict_part)
        
        return clean_options_file, db_bench_args, reasoning, changed_value_dict

    # Handle cases 1-3 normally
    matches = request_gpt(system_content, user_contents, None, temperature)
    
    if matches is not None:
        clean_options_file, changed_value_dict, db_bench_args = cleanup_options_file(matches.group(2), db_bench_args)
        reasoning = matches.group(1) + matches.group(3)
        return clean_options_file, db_bench_args, reasoning, changed_value_dict
    
    return "", db_bench_args, "", {}

def midway_options_file_generation(options, db_bench_args, device_information, trace_result, complete_store: CompleteDataStore):
    """Generate midway options file."""
    log_update("[OG] Generating midway options file")
    
    # Generate the prompt
    system_content, user_content = generate_midway_prompt(complete_store, options, device_information)
    
    # Get GPT response
    matches = request_gpt(system_content, user_content, None, 0.4)
    
    # Process the response
    clean_options_file = ""
    reasoning = ""
    changed_value_dict = {}
    
    if matches is not None:
        clean_options_file, changed_value_dict, _ = cleanup_options_file(matches.group(2), db_bench_args)
        reasoning = matches.group(1) + matches.group(3)
    
    return clean_options_file, db_bench_args, reasoning, changed_value_dict

def dynamic_options_file_generation(db_bench_args, device_information, trace_result, complete_store: CompleteDataStore, rocksdb_data):
    """Generate dynamic options file."""
    log_update("[OG] Generating dynamic options file")
    
    # Generate the prompt
    system_content, user_content = generate_dynamic_prompt(complete_store, trace_result, rocksdb_data, device_information)
    
    # Get GPT response
    matches = request_gpt(system_content, user_content, None, 0.4)
    
    # Process the response
    clean_options_file = ""
    reasoning = ""
    changed_value_dict = {}
    
    if matches is not None:
        clean_options_file, changed_value_dict, _ = cleanup_options_file(matches.group(2), db_bench_args)
        reasoning = matches.group(1) + matches.group(3)
    
    return clean_options_file, db_bench_args, reasoning, changed_value_dict

def error_correction_options_file_generation(error_options, db_bench_args, reasoning, changed_value_dict, error_reason, iteration):
    """Generate error correction options file."""
    log_update("[OG] Generating error correction options file", also_print=True)
    
    system_content, user_content = generate_error_correction_prompt(error_options, db_bench_args, error_reason)
    matches = request_gpt(system_content, user_content, None, 0.4)
    
    if matches is not None:
        clean_options_file, new_changes, db_bench_args = cleanup_options_file(matches.group(2), db_bench_args)
        reasoning += "\n" + matches.group(1) + matches.group(3)
        changed_value_dict.update(new_changes)
        return clean_options_file, db_bench_args, reasoning, changed_value_dict
    
    return "", db_bench_args, reasoning, changed_value_dict


def generate_fine_tuning_options(fine_tuning_options, db_bench_args, changed_value_dict):
    """Generate fine-tuning options."""
    if ABSTRACTION:
        fine_tuning_options = convert_options_to_randomdb(fine_tuning_options)
        changed_value_dict = convert_dicts_to_randomdb(changed_value_dict)

    device_info = system_info(get_fio_result(FIO_RESULT_PATH))
    trace_result = analyze_tracefile(DB_PATH + "/tracefile")

    system_content, user_contents, assistant_contents = generate_fine_tuning_prompt(
        fine_tuning_options, changed_value_dict, device_info, trace_result
    )

    matches = request_gpt(system_content, user_contents, assistant_contents, 0.4)

    if matches is not None:
        clean_options_file, changes, db_bench_args = cleanup_options_file(matches.group(2), db_bench_args)
        reasons = matches.group(1) + matches.group(3)
        return clean_options_file, db_bench_args, reasons, changes

    return "", db_bench_args, "", {}
