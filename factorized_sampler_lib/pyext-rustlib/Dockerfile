# Dockerfile

# Step 1: Choose a base image with glibc 2.17
FROM centos:7

RUN sed -e 's|^mirrorlist=|#mirrorlist=|g' \
       -e 's|^#baseurl=http://mirror.centos.org|baseurl=https://mirrors.aliyun.com|g' \
       -i /etc/yum.repos.d/CentOS-Base.repo
RUN yum clean all && yum makecache

# Step 2: Install dependencies
RUN yum update -y && \
    yum install -y gcc make cargo rustup openssl-devel wget && \
    yum clean all

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain nightly

# Ensure that the cargo binary is in PATH
ENV PATH="/root/.cargo/bin:${PATH}"


RUN rustup toolchain add nightly
RUN rustup default nightly-2022-06-19

# Step 4: Set the working directory
WORKDIR /usr/src/rustlib

# Copy the current directory contents into the container at /usr/src/rustlib
COPY . .

# Define the command to run when launching the container
CMD ["echo", "Build completed, please copy the artifact from /output"]