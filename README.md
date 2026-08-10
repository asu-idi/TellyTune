# TellyTune
This project aims to determine the best configuration for RocksDB using the assistance of LLMs. The process is completely automated, with the user only needing to run their workload.

## Prerequisites
The following instructions are for Ubuntu 20.04 and require Python 3.6 or higher:  

Install dependencies
```bash
apt-get update && apt-get install -y build-essential libgflags-dev libsnappy-dev zlib1g-dev libbz2-dev liblz4-dev libzstd-dev git python3 python3-pip wget fio 
```

Download the TellyTune and RocksDB repositories:
```bash
git clone https://github.com/veedata/TellyTune
wget https://github.com/facebook/rocksdb/archive/refs/tags/v8.8.1.tar.gz
tar -xzf v8.8.1.tar.gz
```

Copy modified trace_analyzer and db_bench_tool to RocksDB
```bash
cp ./TellyTune/trace_analyzer/tools/* ./rocksdb-8.8.1/tools/
cp ./TellyTune/db_bench_dynamic_opts/* ./rocksdb-8.8.1/tools/
```

Setup TellyTune
```bash
cd ./TellyTune
pip install -r requirements.txt

cd ../rocksdb-8.8.1
make -j static_lib db_bench trace_analyzer
```

> **Important!!** The cgroup_manager.py and drop_cache.sh scripts requires root privileges. My way of getting around this:
```bash
sudo visudo
```
```bash
# Unless you know what you are doing, add the following lines **as is** to the end of visudo. 
# It allows **all** users to run cgroup_helper.sh and drop_cache.sh without a password (or being sudoers). 
ALL ALL= NOPASSWD: /path/to/TellyTune/utils/helpers/cgroup_helper.sh
ALL ALL= NOPASSWD: /path/to/TellyTune/utils/helpers/drop_caches.sh
```
  
## How to use
To run the tests, run the following command:

Go to TellyTune repo folder
Create `.env` file
```bash
nano .env
```

and put your OpenAI API Key
```.env
OPENAI_API_KEY="sk-..."
```

Make sure the paths in `utils/constant.py` are correctly set for your system.  
Run main.py
```bash
python3 main.py
```
