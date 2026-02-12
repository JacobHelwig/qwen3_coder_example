#!/bin/bash
export PATH="$CONDA_PREFIX/bin:$PATH"
huggingface-cli download Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 --local-dir ./models/Qwen3-Coder-30B-A3B-Instruct-FP8
