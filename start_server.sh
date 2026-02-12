#!/bin/bash
export PATH="$CONDA_PREFIX/bin:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# export NCCL_P2P_DISABLE=1 # only dive8 and dive9
PORT=8001 # change if `OSError: [Errno 98] Address already in use` occurs 
export CUDA_VISIBLE_DEVICES=0,6

# increasing both of these inflates the GPU memory usage, but allows for longer context. Adjust as needed.
NUM_PROMPT_TOKENS=2048
NUM_RESPONSE_TOKENS=32768
MAX_MODEL_LEN=$((NUM_PROMPT_TOKENS + NUM_RESPONSE_TOKENS))

# on dive7, it hangs up with tensor-parallel-size=2. Set pp=2 (https://github.com/vllm-project/vllm/issues/6614#issuecomment-2460620416)
vllm serve ./models/Qwen3-Coder-30B-A3B-Instruct-FP8 \
  --port $PORT \
  --pipeline-parallel-size 2 \
  --max-model-len $MAX_MODEL_LEN

#   --enforce-eager \ # skips torch compile to reduce memory usage, but slows down inference 
#   --gpu-memory-utilization 0.98 # amnt of GPU memory to use. 0.9 by default



