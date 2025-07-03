pwd=$(pwd)
data_dir=$(pwd)/datasets/tpch
echo $data_dir
mkdir -p $data_dir
cd $data_dir
git clone git@github.com:electrum/tpch-dbgen.git
cd tpch-dbgen
make
./dbgen -s 0.1
mv *.tbl $data_dir
cd $pwd
python read_tpch.py