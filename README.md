# Qwen3-Coder vLLM Example

Minimal example: download model, start vLLM server, send a CodeForces coding prompt.

## Notes

Previously tried with model Qwen/Qwen3-Coder-Next, but it's too big for 2 A100s. Switched to Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8.

## Setup

```bash
conda create -n vllm python=3.12 -y
conda activate vllm
uv pip install vllm>=0.15.0 gpustat
```

## Step 1: Download the model

```bash
bash download_model.sh
```

## Step 2: Start the server

```bash
bash start_server.sh
```

Output:

```bash
(vllm) jacob.a.helwig@csce-dive7:/nvme-data/jacob/qwen3_coder_example$ bash start_server.sh 
(APIServer pid=2725101) INFO 02-12 14:49:56 [utils.py:325] 
(APIServer pid=2725101) INFO 02-12 14:49:56 [utils.py:325]        █     █     █▄   ▄█
(APIServer pid=2725101) INFO 02-12 14:49:56 [utils.py:325]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.15.1
(APIServer pid=2725101) INFO 02-12 14:49:56 [utils.py:325]   █▄█▀ █     █     █     █  model   ./models/Qwen3-Coder-30B-A3B-Instruct-FP8
(APIServer pid=2725101) INFO 02-12 14:49:56 [utils.py:325]    ▀▀  ▀▀▀▀▀ ▀▀▀▀▀ ▀     ▀
(APIServer pid=2725101) INFO 02-12 14:49:56 [utils.py:325] 
(APIServer pid=2725101) INFO 02-12 14:49:56 [utils.py:261] non-default args: {'model_tag': './models/Qwen3-Coder-30B-A3B-Instruct-FP8', 'api_server_count': 1, 'port': 8001, 'model': './models/Qwen3-Coder-30B-A3B-Instruct-FP8', 'max_model_len': 34816, 'pipeline_parallel_size': 2}
(APIServer pid=2725101) INFO 02-12 14:49:56 [model.py:541] Resolved architecture: Qwen3MoeForCausalLM
(APIServer pid=2725101) INFO 02-12 14:49:56 [model.py:1561] Using max model len 34816
(APIServer pid=2725101) INFO 02-12 14:49:57 [scheduler.py:226] Chunked prefill is enabled with max_num_batched_tokens=2048.
(APIServer pid=2725101) INFO 02-12 14:49:57 [vllm.py:624] Asynchronous scheduling is enabled.
(EngineCore_DP0 pid=2725549) INFO 02-12 14:50:10 [core.py:96] Initializing a V1 LLM engine (v0.15.1) with config: model='./models/Qwen3-Coder-30B-A3B-Instruct-FP8', speculative_config=None, tokenizer='./models/Qwen3-Coder-30B-A3B-Instruct-FP8', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=34816, download_dir=None, load_format=auto, tensor_parallel_size=1, pipeline_parallel_size=2, data_parallel_size=1, disable_custom_all_reduce=False, quantization=fp8, enforce_eager=False, enable_return_routed_experts=False, kv_cache_dtype=auto, device_config=cuda, structured_outputs_config=StructuredOutputsConfig(backend='auto', disable_fallback=False, disable_any_whitespace=False, disable_additional_properties=False, reasoning_parser='', reasoning_parser_plugin='', enable_in_reasoning=False), observability_config=ObservabilityConfig(show_hidden_metrics_for_version=None, otlp_traces_endpoint=None, collect_detailed_traces=None, kv_cache_metrics=False, kv_cache_metrics_sample=0.01, cudagraph_metrics=False, enable_layerwise_nvtx_tracing=False, enable_mfu_metrics=False, enable_mm_processor_stats=False, enable_logging_iteration_details=False), seed=0, served_model_name=./models/Qwen3-Coder-30B-A3B-Instruct-FP8, enable_prefix_caching=True, enable_chunked_prefill=True, pooler_config=None, compilation_config={'level': None, 'mode': <CompilationMode.VLLM_COMPILE: 3>, 'debug_dump_path': None, 'cache_dir': '', 'compile_cache_save_format': 'binary', 'backend': 'inductor', 'custom_ops': ['+quant_fp8', 'none', '+quant_fp8'], 'splitting_ops': ['vllm::unified_attention', 'vllm::unified_attention_with_output', 'vllm::unified_mla_attention', 'vllm::unified_mla_attention_with_output', 'vllm::mamba_mixer2', 'vllm::mamba_mixer', 'vllm::short_conv', 'vllm::linear_attention', 'vllm::plamo2_mamba_mixer', 'vllm::gdn_attention_core', 'vllm::kda_attention', 'vllm::sparse_attn_indexer', 'vllm::rocm_aiter_sparse_attn_indexer', 'vllm::unified_kv_cache_update'], 'compile_mm_encoder': False, 'compile_sizes': [], 'compile_ranges_split_points': [2048], 'inductor_compile_config': {'enable_auto_functionalized_v2': False, 'combo_kernels': True, 'benchmark_combo_kernel': True}, 'inductor_passes': {}, 'cudagraph_mode': <CUDAGraphMode.FULL_AND_PIECEWISE: (2, 1)>, 'cudagraph_num_of_warmups': 1, 'cudagraph_capture_sizes': [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168, 176, 184, 192, 200, 208, 216, 224, 232, 240, 248, 256, 272, 288, 304, 320, 336, 352, 368, 384, 400, 416, 432, 448, 464, 480, 496, 512], 'cudagraph_copy_inputs': False, 'cudagraph_specialize_lora': True, 'use_inductor_graph_partition': False, 'pass_config': {'fuse_norm_quant': True, 'fuse_act_quant': True, 'fuse_attn_quant': False, 'eliminate_noops': True, 'enable_sp': False, 'fuse_gemm_comms': False, 'fuse_allreduce_rms': False}, 'max_cudagraph_capture_size': 512, 'dynamic_shapes_config': {'type': <DynamicShapesType.BACKED: 'backed'>, 'evaluate_guards': False, 'assume_32_bit_indexing': True}, 'local_cache_dir': None, 'static_all_moe_layers': []}
(EngineCore_DP0 pid=2725549) WARNING 02-12 14:50:10 [multiproc_executor.py:910] Reducing Torch parallelism from 56 threads to 1 to avoid unnecessary CPU contention. Set OMP_NUM_THREADS in the external environment to tune this value as needed.
INFO 02-12 14:50:27 [parallel_state.py:1212] world_size=2 rank=0 local_rank=0 distributed_init_method=tcp://127.0.0.1:52205 backend=nccl
INFO 02-12 14:50:27 [parallel_state.py:1212] world_size=2 rank=1 local_rank=1 distributed_init_method=tcp://127.0.0.1:52205 backend=nccl
INFO 02-12 14:50:27 [pynccl.py:111] vLLM is using nccl==2.27.5
INFO 02-12 14:50:31 [parallel_state.py:1423] rank 1 in world size 2 is assigned as DP rank 0, PP rank 1, PCP rank 0, TP rank 0, EP rank 0
INFO 02-12 14:50:31 [parallel_state.py:1423] rank 0 in world size 2 is assigned as DP rank 0, PP rank 0, PCP rank 0, TP rank 0, EP rank 0
(Worker_PP0 pid=2725966) INFO 02-12 14:50:31 [gpu_model_runner.py:4033] Starting to load model ./models/Qwen3-Coder-30B-A3B-Instruct-FP8...
(Worker_PP0 pid=2725966) INFO 02-12 14:50:34 [cuda.py:364] Using FLASH_ATTN attention backend out of potential backends: ('FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION')
(Worker_PP0 pid=2725966) INFO 02-12 14:50:34 [fp8.py:328] Using MARLIN Fp8 MoE backend out of potential backends: ['AITER', 'FLASHINFER_TRTLLM', 'FLASHINFER_CUTLASS', 'DEEPGEMM', 'BATCHED_DEEPGEMM', 'TRITON', 'BATCHED_TRITON', 'MARLIN'].
Loading safetensors checkpoint shards:   0% Completed | 0/4 [00:00<?, ?it/s]
Loading safetensors checkpoint shards:  25% Completed | 1/4 [00:00<00:02,  1.35it/s]
Loading safetensors checkpoint shards:  50% Completed | 2/4 [00:04<00:05,  2.53s/it]
Loading safetensors checkpoint shards:  75% Completed | 3/4 [00:10<00:04,  4.15s/it]
Loading safetensors checkpoint shards: 100% Completed | 4/4 [00:11<00:00,  2.80s/it]
Loading safetensors checkpoint shards: 100% Completed | 4/4 [00:11<00:00,  2.83s/it]
(Worker_PP0 pid=2725966) 
(Worker_PP1 pid=2725967) WARNING 02-12 14:50:46 [marlin_utils_fp8.py:97] Your GPU does not have native support for FP8 computation but FP8 quantization is being used. Weight-only FP8 compression will be used leveraging the Marlin kernel. This may degrade performance for compute-heavy workloads.
(Worker_PP0 pid=2725966) INFO 02-12 14:50:46 [default_loader.py:291] Loading weights took 11.37 seconds
(Worker_PP0 pid=2725966) WARNING 02-12 14:50:46 [marlin_utils_fp8.py:97] Your GPU does not have native support for FP8 computation but FP8 quantization is being used. Weight-only FP8 compression will be used leveraging the Marlin kernel. This may degrade performance for compute-heavy workloads.
(Worker_PP0 pid=2725966) INFO 02-12 14:50:51 [gpu_model_runner.py:4130] Model loading took 15.39 GiB memory and 18.229109 seconds
(Worker_PP0 pid=2725966) INFO 02-12 14:50:59 [backends.py:812] Using cache directory: /home/jacob.a.helwig/.cache/vllm/torch_compile_cache/09c8fca578/rank_0_0/backbone for vLLM's torch.compile
(Worker_PP0 pid=2725966) INFO 02-12 14:50:59 [backends.py:872] Dynamo bytecode transform time: 7.87 s
(Worker_PP1 pid=2725967) INFO 02-12 14:51:16 [backends.py:302] Cache the graph of compile range (1, 2048) for later use
(Worker_PP0 pid=2725966) INFO 02-12 14:51:17 [backends.py:302] Cache the graph of compile range (1, 2048) for later use
(Worker_PP0 pid=2725966) INFO 02-12 14:51:31 [backends.py:319] Compiling a graph for compile range (1, 2048) takes 25.80 s
(Worker_PP0 pid=2725966) INFO 02-12 14:51:31 [monitor.py:34] torch.compile takes 33.66 s in total
(Worker_PP0 pid=2725966) INFO 02-12 14:51:33 [gpu_worker.py:356] Available KV cache memory: 55.32 GiB
(EngineCore_DP0 pid=2725549) INFO 02-12 14:51:34 [kv_cache_utils.py:1307] GPU KV cache size: 1,188,048 tokens
(EngineCore_DP0 pid=2725549) INFO 02-12 14:51:34 [kv_cache_utils.py:1312] Maximum concurrency for 34,816 tokens per request: 34.12x
Capturing CUDA graphs (mixed prefill-decode, PIECEWISE): 100%|█████████████████████████| 51/51 [00:16<00:00,  3.17it/s]
Capturing CUDA graphs (decode, FULL): 100%|████████████████████████████████████████████| 35/35 [00:11<00:00,  3.10it/s]
(Worker_PP0 pid=2725966) INFO 02-12 14:52:06 [gpu_model_runner.py:5063] Graph capturing finished in 28 secs, took 0.55 GiB
(EngineCore_DP0 pid=2725549) INFO 02-12 14:52:08 [core.py:272] init engine (profile, create kv cache, warmup model) took 77.86 seconds
(EngineCore_DP0 pid=2725549) INFO 02-12 14:52:10 [vllm.py:624] Asynchronous scheduling is enabled.
(APIServer pid=2725101) INFO 02-12 14:52:10 [api_server.py:665] Supported tasks: ['generate']
(APIServer pid=2725101) WARNING 02-12 14:52:10 [model.py:1371] Default vLLM sampling parameters have been overridden by the model's `generation_config.json`: `{'repetition_penalty': 1.05, 'temperature': 0.7, 'top_k': 20, 'top_p': 0.8}`. If this is not intended, please relaunch vLLM instance with `--generation-config vllm`.
(APIServer pid=2725101) INFO 02-12 14:52:10 [serving.py:177] Warming up chat template processing...
(APIServer pid=2725101) INFO 02-12 14:52:11 [hf.py:310] Detected the chat template content format to be 'string'. You can set `--chat-template-content-format` to override this.
(APIServer pid=2725101) INFO 02-12 14:52:11 [serving.py:212] Chat template warmup completed in 537.6ms
(APIServer pid=2725101) INFO 02-12 14:52:11 [api_server.py:946] Starting vLLM API server 0 on http://0.0.0.0:8001
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:38] Available routes are:
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /openapi.json, Methods: GET, HEAD
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /docs, Methods: GET, HEAD
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /docs/oauth2-redirect, Methods: GET, HEAD
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /redoc, Methods: GET, HEAD
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /scale_elastic_ep, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /is_scaling_elastic_ep, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /tokenize, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /detokenize, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /inference/v1/generate, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /pause, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /resume, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /is_paused, Methods: GET
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /metrics, Methods: GET
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /health, Methods: GET
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /v1/chat/completions, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /v1/chat/completions/render, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /v1/responses, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /v1/responses/{response_id}, Methods: GET
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /v1/responses/{response_id}/cancel, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /v1/audio/transcriptions, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /v1/audio/translations, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /v1/completions, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /v1/completions/render, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /v1/messages, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /v1/models, Methods: GET
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /load, Methods: GET
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /version, Methods: GET
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /ping, Methods: GET
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /ping, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /invocations, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /classify, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /v1/embeddings, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /score, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /v1/score, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /rerank, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /v1/rerank, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /v2/rerank, Methods: POST
(APIServer pid=2725101) INFO 02-12 14:52:11 [launcher.py:46] Route: /pooling, Methods: POST
(APIServer pid=2725101) INFO:     Started server process [2725101]
(APIServer pid=2725101) INFO:     Waiting for application startup.
(APIServer pid=2725101) INFO:     Application startup complete.
(Worker_PP0 pid=2725966) /data/jacob/anaconda3/envs/vllm/lib/python3.12/site-packages/vllm/distributed/parallel_state.py:650: UserWarning: The given buffer is not writable, and PyTorch does not support non-writable tensors. This means you can write to the underlying (supposedly non-writable) buffer using the tensor. You may want to copy the buffer to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /pytorch/torch/csrc/utils/tensor_new.cpp:1581.)
(Worker_PP0 pid=2725966)   object_tensor = torch.frombuffer(pickle.dumps(obj), dtype=torch.uint8)
[rank0]:[W212 14:52:55.580810981 ProcessGroupNCCL.cpp:4004] Warning: An unbatched P2P op (send/recv) was called on this ProcessGroup with size 2.  In lazy initialization mode, this will result in a new 2-rank NCCL communicator to be created. (function operator())
[rank1]:[W212 14:52:55.581115704 ProcessGroupNCCL.cpp:4004] Warning: An unbatched P2P op (send/recv) was called on this ProcessGroup with size 2.  In lazy initialization mode, this will result in a new 2-rank NCCL communicator to be created. (function operator())
(APIServer pid=2725101) INFO 02-12 14:53:01 [loggers.py:257] Engine 000: Avg prompt throughput: 91.5 tokens/s, Avg generation throughput: 42.1 tokens/s, Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 0.1%, Prefix cache hit rate: 0.0%
(APIServer pid=2725101) INFO 02-12 14:53:11 [loggers.py:257] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 77.7 tokens/s, Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 0.2%, Prefix cache hit rate: 0.0%
(APIServer pid=2725101) INFO 02-12 14:53:21 [loggers.py:257] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 77.2 tokens/s, Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 0.2%, Prefix cache hit rate: 0.0%
(APIServer pid=2725101) INFO:     127.0.0.1:37802 - "POST /v1/chat/completions HTTP/1.1" 200 OK
(APIServer pid=2725101) INFO 02-12 14:53:31 [loggers.py:257] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 7.8 tokens/s, Running: 0 reqs, Waiting: 0 reqs, GPU KV cache usage: 0.0%, Prefix cache hit rate: 0.0%
(APIServer pid=2725101) INFO 02-12 14:53:41 [loggers.py:257] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 0.0 tokens/s, Running: 0 reqs, Waiting: 0 reqs, GPU KV cache usage: 0.0%, Prefix cache hit rate: 0.0%

```

## Step 3: Send a request

In a separate terminal:

```bash
python send_request.py
```

Output:

(vllm) jacob.a.helwig@csce-dive7:/nvme-data/jacob/qwen3_coder_example$ python send_request.py 
============================================================
PROMPT: 
You are an expert competitive programmer. You will be given a problem statement, test case constraints and example test inputs and outputs. Please reason step by step about the solution (that must respect memory and time limits), then provide a complete implementation in python3.

Your solution must read input from standard input (stdin), write output to standard output (stdout).
Do not include any debug prints or additional output.

Put your final solution within a single code block:
```python
<your code here>
```

Execution time limit: 4.0 seconds
Memory limit: 512.0 MB

## Problem
Phoenix loves playing with bits — specifically, by using the bitwise operations AND, OR, and XOR. He has n integers a_1, a_2, ..., a_n, and will perform q of the following queries:

1. replace all numbers a_i where l <= a_i <= r with a_i AND x;
2. replace all numbers a_i where l <= a_i <= r with a_i OR x;
3. replace all numbers a_i where l <= a_i <= r with a_i XOR x;
4. output how many distinct integers a_i where l <= a_i <= r.

For each query, Phoenix is given l, r, and x. Note that he is considering the values of the numbers, not their indices.

## Input Format
The first line contains two integers n and q (1 <= n <= 2*10^5; 1 <= q <= 10^5) — the number of integers and the number of queries, respectively.

The second line contains n integers a_1, a_2, ..., a_n (0 <= a_i < 2^20) — the integers that Phoenix starts with.

The next q lines contain the queries. For each query, the first integer of each line is t (1 <= t <= 4) — the type of query.

If t in {1, 2, 3}, then three integers l_i, r_i, and x_i will follow (0 <= l_i, r_i, x_i < 2^20; l_i <= r_i).

Otherwise, if t=4, two integers l_i and r_i will follow (0 <= l_i <= r_i < 2^20).

It is guaranteed that there is at least one query where t=4.

## Output Format
Print the answer for each query where t=4.

## Examples
```input
5 6
5 4 3 2 1
1 2 3 2
4 2 5
3 2 5 3
4 1 6
2 1 1 8
4 8 10
```
```output
3
2
1
```
-----
```input
6 7
6 0 2 3 2 7
1 0 4 3
2 6 8 4
4 0 7
3 2 5 3
1 0 1 2
4 0 3
4 2 7
```
```output
5
1
2
```

## Note
In the first example:

- For the first query, 2 is replaced by 2 AND 2 = 2 and 3 is replaced with 3 AND 2 = 2. The set of numbers is {1, 2, 4, 5}.
- For the second query, there are 3 distinct numbers between 2 and 5: 2, 4, and 5.
- For the third query, 2 is replaced by 2 XOR 3 = 1, 4 is replaced by 4 XOR 3 = 7, and 5 is replaced by 5 XOR 3 = 6. The set of numbers is {1, 6, 7}.
- For the fourth query, there are 2 distinct numbers between 1 and 6: 1 and 6.
- For the fifth query, 1 is replaced by 1 OR 8 = 9. The set of numbers is {6, 7, 9}.
- For the sixth query, there is one distinct number between 8 and 10: 9.

Now solve the problem and return the code.
============================================================

RESPONSE:
I'll solve this step by step.

## Problem Understanding

1. We have `n` integers and `q` queries
2. Queries can be of 4 types:
   - Type 1: Replace all `a_i` where `l ≤ a_i ≤ r` with `a_i AND x`
   - Type 2: Replace all `a_i` where `l ≤ a_i ≤ r` with `a_i OR x`  
   - Type 3: Replace all `a_i` where `l ≤ a_i ≤ r` with `a_i XOR x`
   - Type 4: Count distinct values in range `[l, r]`

## Key Insights

Since we're dealing with values up to 2^20, but need to track distinct values efficiently, I need to think about:
- For operations 1-3: I can just iterate through all elements and apply the operation when they're in range
- For operation 4: I need to quickly count distinct values in a range [l, r]
- Since n, q are up to 2×10^5, brute force approach might work but let me optimize

## Approach

A simple but effective approach:
1. Store all current values
2. For operations 1-3: iterate through all elements and apply operation if in range
3. For operation 4: iterate through all current values and count those in range [l,r]

Wait, that's not efficient enough. Let me think differently.

Let me try a more efficient data structure approach:
- Store multiset/dictionary of current values and their counts
- For operations 1-3: go through all entries, if value in range, update it (remove old, add new)
- For operation 4: count elements in dictionary that are in range

Actually, even simpler approach:
1. Keep array of current values
2. Use frequency map to track distinct values and counts
3. For each operation:
   - Operation 1-3: iterate through array, modify those in range, update frequency map
   - Operation 4: iterate through frequency map and count elements in range

Let me trace the first example:
Initial: [5, 4, 3, 2, 1], freq = {1:1, 2:1, 3:1, 4:1, 5:1}
Query 1 (type 1, l=2, r=3, x=2): 2→2&2=2, 3→3&2=2. New: [5, 4, 2, 2, 1], freq = {1:1, 2:2, 4:1, 5:1}
Query 4 (l=2, r=5): Values in range = {2,4,5} → count = 3
Query 3 (l=2, r=5, x=3): 2→2^3=1, 4→4^3=7, 5→5^3=6. New: [1, 7, 2, 1, 6], freq = {1:2, 2:1, 6:1, 7:1}
Query 4 (l=1, r=6): Values in range = {1,2,6} → count = 3? Wait, looking at output it's 2...

Let me recheck. After query 3, we have [1, 7, 2, 1, 6]. The distinct values in range [1,6] are 1,2,6. That's 3. But expected is 2.

Let me carefully re-read... 
After query 3: we have values 1,7,2,1,6. In range [1,6]: 1(appears twice), 2, 6. So there are 3 distinct values.
But output says 2.

Wait, let me see what happens before that:
Before operation 3: [5,4,2,2,1] 
Query 3: Replace where 2≤a_i≤5 with a_i XOR 3
So 2→2^3=1, 2→2^3=1, 4→4^3=7, 5→5^3=6. 
We get [5, 7, 1, 1, 6]. Oh wait, I was wrong about which elements match.

Query 3: Replace where 2≤a_i≤5 with a_i XOR 3
Values 2,2,4,5 match this range
2^3=1, 2^3=1, 4^3=7, 5^3=6
So we get [5, 7, 1, 1, 6] 

Now count distinct values in range [1,6] = {1, 5, 6, 7}. That's 4, but the output shows 2.

Hmm, that's still wrong. Wait, I think I misunderstood.
Initial: [5,4,3,2,1] 
Query 1 (AND): 2->2&2=2, 3->3&2=2. So [5,4,2,2,1]
Query 4: Count distinct in [2,5] → 4,2,5 (three values) → answer should be 3

Let me restart from the beginning:
Initial: [5,4,3,2,1], distinct set S = {1,2,3,4,5}

Query 1 (type 1, l=2, r=3, x=2): a_i where 2≤a_i≤3 gets changed to a_i & 2
Value 2: 2&2 = 2, Value 3: 3&2 = 2  
So array becomes [5,4,2,2,1], distinct set = {1,2,4,5}
Query 4 (l=2,r=5): Count distinct values in [2,5] = {2,4,5} → 3 ✓

Query 3 (type 3, l=2,r=5,x=3): a_i where 2≤a_i≤5 gets changed to a_i ^ 3
Values 4,2,2,5 match condition → 4^3=7, 2^3=1, 2^3=1, 5^3=6
So array becomes [5,7,1,1,6], distinct set = {1,5,6,7}
Query 4 (l=1,r=6): Count distinct values in [1,6] = {1,5,6} → 3... 

Still not right, let me carefully check the sequence of operations once again.

## Better Approach Using Frequency Map

Let me implement a cleaner version:
1. Store current numbers in an array
2. Maintain a dictionary mapping value to its frequency
3. Handle operations efficiently

Actually, let's re-read: the operations on range l≤a_i≤r mean we operate on actual values in that range, not on positions. And we can also remove duplicates from our frequency map when values change.

The most straightforward approach would be:
1. Store frequencies of current numbers
2. For operations 1-3: iterate through numbers and update those in range
3. For operations 4: iterate through frequencies and count elements in range

Let's use Python dict as a frequency counter, update when needed.

```python
import sys
from collections import defaultdict

def main():
    n, q = map(int, input().split())
    a = list(map(int, input().split()))
    
    # Maintain frequency of current values
    freq = defaultdict(int)
    for val in a:
        freq[val] += 1
    
    for _ in range(q):
        query = list(map(int, input().split()))
        t = query[0]
        
        if t == 1:  # AND operation
            l, r, x = query[1], query[2], query[3]
            new_freq = defaultdict(int)
            for val, count in freq.items():
                if l <= val <= r:
                    new_val = val & x
                    new_freq[new_val] += count
                else:
                    new_freq[val] += count
            freq = new_freq
            
        elif t == 2:  # OR operation
            l, r, x = query[1], query[2], query[3]
            new_freq = defaultdict(int)
            for val, count in freq.items():
                if l <= val <= r:
                    new_val = val | x
                    new_freq[new_val] += count
                else:
                    new_freq[val] += count
            freq = new_freq
            
        elif t == 3:  # XOR operation
            l, r, x = query[1], query[2], query[3]
            new_freq = defaultdict(int)
            for val, count in freq.items():
                if l <= val <= r:
                    new_val = val ^ x
                    new_freq[new_val] += count
                else:
                    new_freq[val] += count
            freq = new_freq
            
        else:  # Count distinct values in range [l, r]
            l, r = query[1], query[2]
            count = 0
            for val in freq:
                if l <= val <= r:
                    count += 1
            print(count)

if __name__ == "__main__":
    main()
```

============================================================
Prompt tokens:     915
Completion tokens: 2048
Total tokens:      2963
Wall-clock time:   28.06s
============================================================

<!-- # outline

I would like to generate an ultra-minimal example of setting up a vllm server, issuing a request, and receiving a response. 

Here are the components to include:

1. requirements.txt for installing vllm and deps
2. script for downloading the model to a target directory; lets do  Qwen/Qwen3-Coder-Next (https://github.com/QwenLM/Qwen3-Coder/blob/main/qwen3_coder_next_tech_report.pdf). 
3. script for starting the vllm server with that model; instructions from the vllm docs are below, feel free to refer to them if needed
4. script for issuing a request to the server and printing the response. Since it is a coding model, I want to issue a code generation request. The code to be generated should be somewhat complex so that the model has to reason before writing the code, and the code requires a non-trivial amount of tokens. The purpose herre is to test whether our GPUs can handle the load and whether the server is set up correctly. I've included a CodeForces prompt below which should be used. In addition to printing the request and the response, please also print statistics such as the number of tokens in the request, the number of tokens in the response, and the time taken for the response.
5. Update the readme to include instructions for all steps above.

# Qwen3-Coder Usage Guide

Source: https://github.com/vllm-project/recipes/blob/a6c00a924c2f30c1bd10ef1375e7e8cde688fced/Qwen/Qwen3-Coder-480B-A35B.md

[Qwen3-Coder](https://github.com/QwenLM/Qwen3-Coder) is an advanced large language model created by the Qwen team from Alibaba Cloud. vLLM already supports Qwen3-Coder, and `tool-call` functionality will be available in vLLM v0.10.0 and higher You can install vLLM with `tool-call` support using the following method:

## Installing vLLM

```bash
uv venv
source .venv/bin/activate
uv pip install -U vllm --torch-backend auto

```

## Launching Qwen3-Coder with vLLM

### Serving on 8xH200 (or H20) GPUs (141GB × 8)

**BF16 Model**

```bash
vllm serve Qwen/Qwen3-Coder-480B-A35B-Instruct \
  --max-model-len 32000 \
  --enable-expert-parallel \
  --tensor-parallel-size 8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
```

**FP8 Model**

```bash
VLLM_USE_DEEP_GEMM=1 vllm serve Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8 \
  --max-model-len 131072 \
  --enable-expert-parallel \
  --data-parallel-size 8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
```

## Performance Metrics

### Evaluation
We launched `Qwen3-Coder-480B-A35B-Instruct-FP8` using vLLM and evaluated its performance using  [EvalPlus](https://github.com/evalplus/evalplus). The results are displayed below:

| Dataset | Test Type | Pass@1 Score |
|-----------|-----------|--------------|
| HumanEval | Base tests | 0.939 |
| HumanEval+ | Base + extra tests | 0.902 |
| MBPP | Base tests | 0.918 |
| MBPP+ | Base + extra tests | 0.794 |

### Benchmarking
We used the following script to benchmark `Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8`

```bash
vllm bench serve \
  --backend vllm \
  --model Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8 \
  --endpoint /v1/completions \
  --dataset-name random \
  --random-input 2048 \
  --random-output 1024 \
  --max-concurrency 10 \
  --num-prompt 100
```
If successful, you will see the following output.

```shell
============ Serving Benchmark Result ============
Successful requests:                     100
Benchmark duration (s):                  776.49
Total input tokens:                      204169
Total generated tokens:                  102400
Request throughput (req/s):              0.13
Output token throughput (tok/s):         131.88
Total Token throughput (tok/s):          394.81
---------------Time to First Token----------------
Mean TTFT (ms):                          7639.31
Median TTFT (ms):                        6935.71
P99 TTFT (ms):                           13766.68
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          68.43
Median TPOT (ms):                        67.23
P99 TPOT (ms):                           72.14
---------------Inter-token Latency----------------
Mean ITL (ms):                           68.43
Median ITL (ms):                         66.34
P99 ITL (ms):                            69.38
==================================================

```


## Using Tips

### BF16 Models
- **Context Length Limitation**: A single H20 node cannot serve the original context length (262144). You can reduce the `max-model-len` or increase `gpu-memory-utilization` to work within memory constraints.

### FP8 Models
- **Context Length Limitation**: A single H20 node cannot serve the original context length (262144). You can reduce the `max-model-len` or increase `gpu-memory-utilization` to work within memory constraints.
- **DeepGEMM Usage**: To use [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), set `VLLM_USE_DEEP_GEMM=1`. Follow the [setup instructions](https://github.com/vllm-project/vllm/blob/main/benchmarks/kernels/deepgemm/README.md#setup) to install it.
- **Tensor Parallelism Issue**: When using `tensor-parallel-size 8`, the following failures are expected. Switch to data-parallel mode using `--data-parallel-size`. 
- **Additional Resources**: Refer to the [Data Parallel Deployment documentation](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment.html) for more parallelism groups.

```shell
ERROR [multiproc_executor.py:511]   File "/vllm/vllm/model_executor/models/qwen3_moe.py", line 336, in <lambda>
ERROR [multiproc_executor.py:511]     lambda prefix: Qwen3MoeDecoderLayer(config=config,
ERROR [multiproc_executor.py:511]                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
ERROR [multiproc_executor.py:511]   File "/vllm/vllm/model_executor/models/qwen3_moe.py", line 278, in __init__
ERROR [multiproc_executor.py:511]     self.mlp = Qwen3MoeSparseMoeBlock(config=config,
ERROR [multiproc_executor.py:511]                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
ERROR [multiproc_executor.py:511]   File "/vllm/vllm/model_executor/models/qwen3_moe.py", line 113, in __init__
ERROR [multiproc_executor.py:511]     self.experts = FusedMoE(num_experts=config.num_experts,
ERROR [multiproc_executor.py:511]                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
ERROR [multiproc_executor.py:511]   File "/vllm/vllm/model_executor/layers/fused_moe/layer.py", line 773, in __init__
ERROR [multiproc_executor.py:511]     self.quant_method.create_weights(layer=self, **moe_quant_params)
ERROR [multiproc_executor.py:511]   File "/vllm/vllm/model_executor/layers/quantization/fp8.py", line 573, in create_weights
ERROR [multiproc_executor.py:511]     raise ValueError(
ERROR [multiproc_executor.py:511] ValueError: The output_size of gate's and up's weight = 320 is not divisible by weight quantization block_n = 128.
```

### Tool Calling
- **Enable Tool Calls**: Add `--tool-call-parser qwen3_coder` to enable tool call parsing functionality, please refer to: [tool_calling](https://docs.vllm.ai/en/latest/features/tool_calling.html)

## Roadmap

- [x] Add benchmark results


## Additional Resources

- [EvalPlus](https://github.com/evalplus/evalplus)
- [Qwen3-Coder](https://github.com/QwenLM/Qwen3-Coder)
- [vLLM Documentation](https://docs.vllm.ai/)

# CodeForces Problem

Source: https://huggingface.co/datasets/open-r1/codeforces/viewer/verifiable-prompts?row=86

You are an expert competitive programmer. You will be given a problem statement, test case constraints and example test inputs and outputs. Please reason step by step about the solution (that must respect memory and time limits), then provide a complete implementation in c++17.

Your solution must read input from standard input (cin), write output to standard output (cout).
Do not include any debug prints or additional output.

Put your final solution within a single code block:
```cpp
<your code here>
```

Execution time limit: 4.0 seconds
Memory limit: 512.0 MB

## Problem
Phoenix loves playing with bits — specifically, by using the bitwise operations AND, OR, and XOR. He has $$$n$$$ integers $$$a_1, a_2, \dots, a_n$$$, and will perform $$$q$$$ of the following queries:

1. replace all numbers $$$a_i$$$ where $$$l \le a_i \le r$$$ with $$$a_i$$$ AND $$$x$$$;
2. replace all numbers $$$a_i$$$ where $$$l \le a_i \le r$$$ with $$$a_i$$$ OR $$$x$$$;
3. replace all numbers $$$a_i$$$ where $$$l \le a_i \le r$$$ with $$$a_i$$$ XOR $$$x$$$;
4. output how many distinct integers $$$a_i$$$ where $$$l \le a_i \le r$$$.

For each query, Phoenix is given $$$l$$$, $$$r$$$, and $$$x$$$. Note that he is considering the values of the numbers, not their indices.

## Input Format
The first line contains two integers $$$n$$$ and $$$q$$$ ($$$1 \le n \le 2 \cdot 10^5$$$; $$$1 \le q \le 10^5$$$) — the number of integers and the number of queries, respectively.

The second line contains $$$n$$$ integers $$$a_1, a_2, \dots, a_n$$$ ($$$0 \le a_i < 2^{20}$$$) — the integers that Phoenix starts with.

The next $$$q$$$ lines contain the queries. For each query, the first integer of each line is $$$t$$$ ($$$1 \le t \le 4$$$) — the type of query.

If $$$t \in \{1, 2, 3\}$$$, then three integers $$$l_i$$$, $$$r_i$$$, and $$$x_i$$$ will follow ($$$0 \le l_i, r_i, x_i < 2^{20}$$$; $$$l_i \le r_i$$$).

Otherwise, if $$$t=4$$$, two integers $$$l_i$$$ and $$$r_i$$$ will follow ($$$0 \le l_i \le r_i < 2^{20}$$$).

It is guaranteed that there is at least one query where $$$t=4$$$.

## Output Format
Print the answer for each query where $$$t=4$$$.

## Examples
```input
5 6
5 4 3 2 1
1 2 3 2
4 2 5
3 2 5 3
4 1 6
2 1 1 8
4 8 10
```
```output
3
2
1
```
-----
```input
6 7
6 0 2 3 2 7
1 0 4 3
2 6 8 4
4 0 7
3 2 5 3
1 0 1 2
4 0 3
4 2 7
```
```output
5
1
2
```

## Note
In the first example:

- For the first query, $$$2$$$ is replaced by $$$2$$$ AND $$$2 = 2$$$ and $$$3$$$ is replaced with $$$3$$$ AND $$$2 = 2$$$. The set of numbers is $$$\{1, 2, 4, 5\}$$$.
- For the second query, there are $$$3$$$ distinct numbers between $$$2$$$ and $$$5$$$: $$$2$$$, $$$4$$$, and $$$5$$$.
- For the third query, $$$2$$$ is replaced by $$$2$$$ XOR $$$3 = 1$$$, $$$4$$$ is replaced by $$$4$$$ XOR $$$3 = 7$$$, and $$$5$$$ is replaced by $$$5$$$ XOR $$$3 = 6$$$. The set of numbers is $$$\{1, 6, 7\}$$$.
- For the fourth query, there are $$$2$$$ distinct numbers between $$$1$$$ and $$$6$$$: $$$1$$$ and $$$6$$$.
- For the fifth query, $$$1$$$ is replaced by $$$1$$$ OR $$$8 = 9$$$. The set of numbers is $$$\{6, 7, 9\}$$$.
- For the sixth query, there is one distinct number between $$$8$$$ and $$$10$$$: $$$9$$$.

Now solve the problem and return the code. -->
