# pyext-rustlib

This is an optimized implementation of the index provider in Rust. It builds as a [pyo3](https://github.com/PyO3/pyo3) extension that can be called from Python.

The pre-packaged library file (`../rustlib.so`) works on x86-64 GNU/Linux.

## How to Build

1. Install Nightly build of Rust: `curl https://sh.rustup.rs -sSf | sh`
2. Run `./build.sh`


mark 一下
我现在需要构建libc的so文件，所以依赖镜像centos7，因为centos7上是glibc2.17，学校服务器上是glibc2.17

所以构建镜像，这个镜像安装了2025.1.21所需要的rust对应可以安装起来的rustc的nightly版本，搜寻许久，最后在issue里找到了https://github.com/neurocard/neurocard/issues/4#issuecomment-950254869

运行build.sh时，会指定`cargo +nightly-2022-06-19 build`
这个版本运行是没有问题的，依赖也根据patch改过了，但是还需要python3.x环境，实测3.12是不行的，最后是3.7没问题，所以还需要进入容器安装python3.7，直接安装miniconda吧

```shell
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
sh Miniconda3-latest-Linux-x86_64.sh
source ~/.bashrc
```
然后创建虚拟环境3.9，记得切换当前环境

docker的执行命令
```shell
docker build -t rustlib-builder .
docker run -d --name rustlib rustlib-builder tail -f /dev/null
docker exec -it rustlib /bin/bash

# 现在进入了容器了 安装py3.7
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
sh Miniconda3-latest-Linux-x86_64.sh
source ~/.bashrc
conda create -n py37 python=3.7
conda activate py37
# build
sh build.sh
# 然后退出容器复制 ctrl + p + q

docker cp rustlib:/usr/src/rustlib.so .
```
