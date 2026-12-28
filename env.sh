# Toolchain for scalable-gr. Usage: source env.sh
# The system defaults (nvcc 13.3, g++-10) are not supported.
export CC=gcc-11
export CXX=g++-11
export CUDACXX=/usr/local/cuda-11.8/bin/nvcc
export CUDAHOSTCXX=g++-11
export SGR_PY=/home/sylab/miniconda3/envs/xplace/bin/python
