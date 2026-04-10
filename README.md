# CUDA — Interview Preparation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Subject: CUDA](https://img.shields.io/badge/Subject-CUDA-76B900)](https://developer.nvidia.com/cuda-zone)

## Overview

This repository provides interview preparation material for CUDA and GPU programming roles. The content targets candidates for positions in high-performance computing, machine learning infrastructure, CUDA library development, and GPU-accelerated systems.

The material progresses from the underlying GPU architecture through the CUDA programming model, memory hierarchy optimisation, and production performance techniques. Each section contains explanatory material and quiz questions reflecting realistic interview scenarios.

## Table of Contents

- [01 GPU Architecture](#01-gpu-architecture)
- [02 CUDA Programming Model](#02-cuda-programming-model)
- [03 Memory and Performance](#03-memory-and-performance)
- [04 Optimisation](#04-optimisation)
- [05 Quizzes](#05-quizzes)
- [How to Use](#how-to-use)
- [Related Repositories](#related-repositories)
- [Contributing](#contributing)

### 01 GPU Architecture

NVIDIA GPU hardware fundamentals that underpin every CUDA optimisation.

- `sm_and_warps.md` — Streaming multiprocessors, warps, warp schedulers, SIMT execution
- `memory_spaces.md` — Global, shared, constant, texture, and register files
- `tensor_cores_and_generations.md` — Tensor cores, mixed precision, architectural generations (Volta → Blackwell)

### 02 CUDA Programming Model

The CUDA software abstractions and how they map to hardware.

- `kernel_launch_and_grid.md` — Threads, blocks, grids, launch configuration, divergence
- `synchronisation.md` — __syncthreads, atomics, cooperative groups, grid-wide sync
- `host_device_interaction.md` — Memory copies, unified memory, zero-copy, pinned memory

### 03 Memory and Performance

Extracting performance from the GPU memory hierarchy.

- `coalescing_and_bandwidth.md` — Global memory coalescing, DRAM burst behaviour, bandwidth analysis
- `shared_memory_and_bank_conflicts.md` — Shared memory layout, banks, padding techniques
- `occupancy_and_latency_hiding.md` — Occupancy limits, latency hiding, warp scheduling effects

### 04 Optimisation

Production CUDA performance techniques.

- `profiling_and_tools.md` — Nsight Compute, Nsight Systems, metric-based optimisation
- `streams_and_concurrency.md` — CUDA streams, events, overlap, multi-GPU
- `libraries_and_kernel_fusion.md` — cuBLAS, cuDNN, Thrust, CUB, JIT, kernel fusion

### 05 Quizzes

Self-assessment quizzes covering each major topic area.

- `quiz_architecture_and_model.md` — GPU hardware and programming model
- `quiz_memory_and_optimisation.md` — Memory hierarchy, coalescing, performance tuning

## How to Use

This repository is structured as a progressive CUDA interview course:

1. **Start with GPU architecture.** Understanding SMs, warps, and memory spaces is prerequisite for every later topic.

2. **Learn the programming model.** Kernel launches, thread/block/grid hierarchy, and the SIMT execution model.

3. **Master the memory hierarchy.** 90% of CUDA performance work is about feeding the SMs — coalescing, shared memory, occupancy.

4. **Apply optimisation techniques.** Profile with Nsight, use streams for concurrency, leverage libraries when possible.

5. **Use the quizzes** to identify weak areas and return to the relevant section.

## Related Repositories

- **[Interview_Computer_Architecture](https://github.com/BrendanJamesLynskey/Interview_Computer_Architecture)** — CPU architecture for context
- **[Interview_AI_Accelerator_Architecture](https://github.com/BrendanJamesLynskey/Interview_AI_Accelerator_Architecture)** — Broader AI accelerator principles
- **[Interview_Transformer_Architecture](https://github.com/BrendanJamesLynskey/Interview_Transformer_Architecture)** — Transformers, a major GPU workload
- **[CUDA repositories (hands-on)](https://github.com/BrendanJamesLynskey?tab=repositories&q=CUDA)** — CUDA_01 through CUDA_10 practical projects

## Contributing

Contributions are welcome. Please ensure:

1. Content is technically accurate for current CUDA toolkit versions
2. Examples compile and run as described
3. Architectural references specify the relevant GPU generation
4. Quiz questions reflect realistic interview scenarios

For significant additions, please open an issue first to discuss scope and approach.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
