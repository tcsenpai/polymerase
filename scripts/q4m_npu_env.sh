# source me: environment to run q4m_run / engine with the NPU (mirrors flm-run.sh of the 1.0.17 install)
F=$HOME/.local/opt/flm-1.0.17
export XILINX_XRT="$F"
export LD_LIBRARY_PATH="$F/lib/x86_64-linux-gnu:$F/lib64:${LD_LIBRARY_PATH:-}"
export Q4M_XCLBIN="$F/xclbins/Qwen4-35B-A3B-NPU2"
