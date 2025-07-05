pwd=$(pwd)
data_dir=$(pwd)/datasets/tpch
echo $data_dir
rm -rf $data_dir
mkdir -p $data_dir
cd $data_dir

if [ -d "tpch-dbgen" ]; then
    echo "tpch-dbgen already exists, skipping clone."
else
    echo "Cloning tpch-dbgen repository..."
    git clone git@github.com:electrum/tpch-dbgen.git
fi
cd tpch-dbgen
if [-d "dbgen" ]; then
    echo "dbgen directory already exists, skipping make."
else
    echo "Compiling tpch-dbgen..."
    make clean
    make
fi
./dbgen -s 40
mv *.tbl $data_dir
cd $pwd
python read_tpch.py