# pyext-rustlib

This is an optimized implementation of the index provider in Rust. It builds as a [pyo3](https://github.com/PyO3/pyo3) extension that can be called from Python.

The pre-packaged library file (`../rustlib.so`) works on x86-64 GNU/Linux.

## How to Build

1. Install Nightly build of Rust: `curl https://sh.rustup.rs -sSf | sh`
2. Run `./build.sh`


mark 
libcso，centos7，centos7glibc2.17，glibc2.17

，2025.1.21rustrustcnightly，，issuehttps://github.com/neurocard/neurocard/issues/4#issuecomment-950254869

build.sh，`cargo +nightly-2022-06-19 build`
，patch，python3.x，3.12，3.7，python3.7，miniconda

```shell
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
sh Miniconda3-latest-Linux-x86_64.sh
source ~/.bashrc
```
3.9，

docker
```shell
docker build -t rustlib-builder .
docker run -d --name rustlib rustlib-builder tail -f /dev/null
docker exec -it rustlib /bin/bash

#  py3.7
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
sh Miniconda3-latest-Linux-x86_64.sh
source ~/.bashrc
conda create -n py37 python=3.7
conda activate py37
# build
sh build.sh
#  ctrl + p + q

docker cp rustlib:/usr/src/rustlib.so .
```
