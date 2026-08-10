import mmap
import os
import struct
import re
import time

from utils.utils import log_update

mmap_file_path = "/tmp/mmap_file.mmap"
status_mmap_file_path = "/tmp/status_mmap_file.mmap"
mmap_size = 1024

def create_mmap_file():
    if not(os.path.exists(mmap_file_path)):
        with open(mmap_file_path, "wb") as f:
            f.write(b'\x00' * mmap_size)
    else:
        log_update("[MMP] MMap file already exists. Setting top bit to 0 to avoid db_bench reads.")
        with open(mmap_file_path, "r+b") as f:
            with mmap.mmap(f.fileno(), mmap_size, access=mmap.ACCESS_WRITE) as m:
                m[0] = 0

def add_mmap_file_to_option(option_file, mmap_str):
    """
    Add the mmap file path to the option string
    """
    pattern = re.compile(r'(\w+)\s*=\s*([\w\.\-]+)')
    
    # Convert mmap_str to a dictionary
    mmap_options = {}
    for match in pattern.finditer(mmap_str):
        key, value = match.groups()
        mmap_options[key] = value
    
    # Update option_file line by line
    updated_lines = []
    for line in option_file.split('\n'):
        match = pattern.match(line)
        if match:
            key, _ = match.groups()
            if key in mmap_options:
                line = f"{key} = {mmap_options[key]}"
        updated_lines.append(line)
    
    updated_option_file = '\n'.join(updated_lines)
    
    return updated_option_file

def convert_option_string_to_list(data):
    """
    Convert the string to a mmap specific list of integers
    """
    dataKey = [
        'max_open_files', 
        'max_total_wal_size', 
        'delete_obsolete_files_period_micros', # Currently ignored
        'max_background_jobs', 
        'max_background_compactions', 
        'max_subcompactions', 
        'stats_dump_period_sec', 
        'compaction_readahead_size', 
        'writable_file_max_buffer_size', 
        'bytes_per_sync', 
        'wal_bytes_per_sync', 
        'delayed_write_rate', 
        'avoid_flush_during_shutdown', 
        'write_buffer_size', 
        'compression', 
        'level0_file_num_compaction_trigger', 
        'max_bytes_for_level_base', 
        'disable_auto_compactions', 
        'memtable_max_range_deletions', 
    ]
    
    # Extract key-value pairs from the input string using regex
    options = {}
    pattern = re.compile(r'(\w+)\s*=\s*([\w\.\-]+)')
    for match in pattern.finditer(data):
        key, value = match.groups()
        options[key] = value
    
    # Create the list of values based on dataKey
    result = []
    for key in dataKey:
        if key in options:
            if options[key].lower() == 'false':
                value = 0
            elif options[key].lower() == 'true':
                value = 1
            elif 'no' in options[key].lower():
                value = 0
            elif 'snappy' in options[key].lower():
                value = 1
            elif 'zlib' in options[key].lower():
                value = 2
            elif 'bzip2' in options[key].lower():
                value = 3
            elif 'lz4' in options[key].lower():
                value = 4
            elif 'lz4hc' in options[key].lower():
                value = 5
            elif 'xpress' in options[key].lower():
                value = 6
            elif 'zstd' in options[key].lower():
                value = 7
            else:
                try:
                    value = int(options[key])
                    if not(-2147483648 <= value <= 2147483647):
                        log_update(f"[MMP] Value for {key} is out of boundaries: {value}. Clamping applied.")
                        value = max(-2147483648, min(2147483647, value))
                except:
                    log_update(f"[MMP] Error converting value of {key} to integer: " + options[key])
                    log_update("[MMP] Forcing value to 0 for key: " + key)
                    value = 0
        else:
            log_update("[MMP] Error key not found in options file: " + key)
            log_update("[MMP] Forcing value to 0 for key: " + key)
            value = 0  # Default value if key is not found
        
        result.append(value)
    
    return result

def write_to_mmap_file(data):
    """
    The file is memory mapped and we do not perform any error checking. 
    All operations are type and order sensistive.
    The data is written in the following order:
    - int max_open_file = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 1);
    - int max_total_wal_size = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 5);
    - int delete_obsolete_files_period_micros = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 9);
    - int max_background_jobs = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 13);
    - int max_background_compactions = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 17);
    - int max_subcompactions = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 21);
    - int stats_dump_period_sec = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 25);
    - int compaction_readahead_size = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 29);
    - int writable_file_max_buffer_size = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 33);
    - int bytes_per_sync = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 37);
    - int wal_bytes_per_sync = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 41);
    - int delayed_write_rate = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 45);
    - int avoid_flush_during_shutdown = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 49);

    - int write_buffer_size = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 53);
    - int compression = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 57);
    - int level0_file_num_compaction_trigger = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 61);
    - int max_bytes_for_level_base = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 65);
    - int disable_auto_compactions = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 69);
    - int memtable_max_range_deletions = *reinterpret_cast<int*>(mmap_dynamic_file_addr_ + 73);
    """

    if type(data) == str:
        data = convert_option_string_to_list(data)
    
    with open(mmap_file_path, "r+b") as f:
        with mmap.mmap(f.fileno(), mmap_size, access=mmap.ACCESS_WRITE) as m:
            
            # Set ready flag to 0 while writing
            m[0] = 0 

            # Write compaction speed and cache size after the flag
            m.seek(1)  # Move to position 1 after the flag byte
            for i in range(len(data)):
                m.write(struct.pack('i', data[i]))

            m[0] = 1  # Flag to indicate "ready"

def create_status_mmap_file():
    if not(os.path.exists(status_mmap_file_path)):
        with open(status_mmap_file_path, "wb") as f:
            f.write(b'\x00' * mmap_size)
    else:
        log_update("[MMP] MMap file already exists. Setting top bit to 1 to allow db_bench writes.")
        with open(status_mmap_file_path, "r+b") as f:
            with mmap.mmap(f.fileno(), mmap_size, access=mmap.ACCESS_WRITE) as m:
                m[0] = 1

def read_from_mmap_file():
    with open(status_mmap_file_path, "r+b") as f:
        with mmap.mmap(f.fileno(), mmap_size, access=mmap.ACCESS_WRITE) as m:
            m[0] = 0 # Set ready flag to 0 while reading
        
    with open(status_mmap_file_path, "r+b") as f:
        with mmap.mmap(f.fileno(), mmap_size, access=mmap.ACCESS_READ) as m:
            m.seek(1)
            data = []
            for i in range(3):
                data.append(struct.unpack('i', m.read(4))[0])

    with open(status_mmap_file_path, "r+b") as f:
        with mmap.mmap(f.fileno(), mmap_size, access=mmap.ACCESS_WRITE) as m:
            m[0] = 1

    return data

class LSMStatusMonitor:
    """Lightweight sampler that polls the status mmap file for LSM health."""

    def __init__(self, poll_interval: float = 1.0):
        self.poll_interval = poll_interval
        self.samples = []
        self.start_time = None
        self._last_sample_time = None

    def start(self):
        self.samples = []
        self.start_time = time.time()
        self._last_sample_time = 0
        self.record()

    def _record_now(self, now_ts: float):
        data = read_from_mmap_file()
        if len(data) < 3:
            return

        sample = {
            "timestamp": now_ts,
            "l0_file_count": data[0],
            "running_compactions": data[1],
            "pending_compactions": data[2],
        }
        self.samples.append(sample)
        self._last_sample_time = now_ts

    def record(self):
        if self.start_time is None:
            return
        now_ts = time.time()
        self._record_now(now_ts)

    def maybe_record(self):
        """Record a new sample if the polling interval has elapsed."""
        if self.start_time is None:
            return

        now_ts = time.time()
        if self._last_sample_time is None or (now_ts - self._last_sample_time) >= self.poll_interval:
            self._record_now(now_ts)

    def stop(self):
        if self.start_time is None:
            return {}
        self.record()
        return {
            "start_time": self.start_time,
            "poll_interval": self.poll_interval,
            "samples": self.samples,
        }
