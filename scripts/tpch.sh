#!/bin/bash
# Script to set up the TPC-H dataset using tpch-dbgen
pwd=$(pwd)
data_dir=./datasets/tpch
echo $data_dir
if [ ! -d "$data_dir" ]; then
    echo "Creating data directory: $data_dir"
    mkdir -p $data_dir
else
    echo "Data directory already exists: $data_dir"
fi
cd $data_dir
rm -rf *.tbl

if [ -d "tpch-dbgen" ]; then
    echo "tpch-dbgen already exists, skipping clone."
else
    echo "Cloning tpch-dbgen repository..."
    git clone git@github.com:electrum/tpch-dbgen.git
fi
cd tpch-dbgen
rm -rf *.tbl
if [ -f "dbgen" ]; then
    echo "dbgen directory already exists, skipping make."
else
    echo "Compiling tpch-dbgen..."
    make clean
    make
fi
./dbgen -s 10
mv *.tbl ../
cd $pwd
python script/read_tpch.py