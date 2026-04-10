# Tensor Cores and GPU Generations — Interview Questions

**Subject:** CUDA / GPU Architecture
**Topic:** Tensor Cores, Mixed Precision, Architectural Generations
**Difficulty tiers:** Fundamentals / Intermediate / Advanced

---

## Fundamentals

### Q1. What is a tensor core, in one sentence?

**Answer:**

A **tensor core** is a specialised execution unit inside an NVIDIA SM that performs a small matrix multiply-accumulate (`D = A × B + C`) in one or a few clock cycles, delivering an order of magnitude more throughput than CUDA cores for the matrix shapes used by deep learning.

### Q2. Walk through the major generations of NVIDIA GPUs and one defining feature of each.

**Answer:**

| Year | Architecture | Defining feature |
|---|---|---|
| 2010 | Fermi | First fully-featured CUDA architecture, ECC, L1/L2 caches |
| 2012 | Kepler | Dynamic parallelism, Hyper-Q (multiple host queues) |
| 2014 | Maxwell | Major efficiency win — same compute on half the power |
| 2016 | Pascal | NVLink, FP16 compute, unified memory page faults |
| 2017 | Volta | Tensor cores (FP16), independent thread scheduling |
| 2018 | Turing | INT8/INT4 tensor cores, RT cores (ray tracing) |
| 2020 | Ampere (A100) | TF32, BF16, sparse tensor cores, third-gen NVLink |
| 2022 | Hopper (H100) | FP8 tensor cores, transformer engine, DPX, distributed shared memory |
| 2024 | Blackwell (B100/B200) | FP4 tensor cores, NVLink switch fabric, second-gen transformer engine |

**Pace observations:**

- Compute throughput roughly doubles per generation.
- Lowest-precision data type halves per generation: FP32 → FP16 → FP8 → FP4.
- Memory bandwidth grows ~50% per generation (HBM2 → HBM2e → HBM3 → HBM3e).
- Power per chip rises to keep pace (250 W → 700 W → 1000 W in datacentre parts).

**Why precision keeps shrinking:**

Deep learning models, particularly LLMs, are increasingly tolerant of low precision. Each precision halving doubles tensor core throughput (same silicon area, half the data per element). FP8 and FP4 work reasonably for inference; training typically uses BF16 or FP8 with FP32 accumulators.

**Interview signal:** A candidate who can place these generations on a timeline and link the precisions to deep-learning trends shows industry-aware knowledge, not just textbook knowledge.

### Q3. What is the difference between FP16, BF16, and TF32?

**Answer:**

These are three 16-bit (or near-16-bit) floating-point formats with very different range and precision trade-offs:

| Format | Total bits | Sign | Exponent | Mantissa | Dynamic range |
|---|---|---|---|---|---|
| FP32 | 32 | 1 | 8 | 23 | ~1e-38 to 1e38 |
| FP16 | 16 | 1 | 5 | 10 | ~6e-5 to 6e4 |
| BF16 | 16 | 1 | 8 | 7 | ~1e-38 to 1e38 |
| TF32 | 19 (uses 32-bit storage) | 1 | 8 | 10 | ~1e-38 to 1e38 |
| FP8 (E4M3) | 8 | 1 | 4 | 3 | ~2e-3 to 4e2 |
| FP8 (E5M2) | 8 | 1 | 5 | 2 | ~6e-5 to 6e4 |

**FP16:**

- IEEE 754 half precision.
- Small range (6 × 10⁴ max) — gradients in deep learning training can easily overflow this, requiring loss scaling.
- High precision (10 mantissa bits) within its range.
- Good for inference; trickier for training.

**BF16 (Brain Float 16):**

- Designed by Google Brain for TPUs, adopted by NVIDIA from Ampere.
- Same 8-bit exponent as FP32 — same dynamic range.
- Only 7 mantissa bits — lower precision than FP16.
- **Massive practical advantage:** drop-in replacement for FP32 in training. No loss scaling, no overflow issues, no special handling.
- Now the dominant format for deep learning training.

**TF32:**

- A "tensor core math" format introduced in Ampere.
- 19 bits internally: 8 exponent (FP32 range) + 10 mantissa (FP16 precision).
- Stored as 32 bits (the lower 13 mantissa bits are zeroed when feeding tensor cores).
- Used by tensor cores when given FP32 input; not a separate storage format.
- Provides FP32-like ergonomics with FP16-like throughput. Default in cuDNN and cuBLAS for FP32 math on Ampere+.

**Why all three exist:**

- **FP16:** Older (Volta, Turing) tensor cores only supported FP16. Still used for inference where range fits.
- **BF16:** Better for training because of FP32 range. Now preferred over FP16.
- **TF32:** Compromise letting "naive FP32 code" benefit from tensor cores without code changes.

**Modern preference (2024):**

- **Training:** BF16 (or FP8 for the most cutting-edge work).
- **Inference:** FP8 or INT8 for the highest-throughput deployments.
- **Legacy code:** TF32 lets it run on tensor cores without rewriting.

---

## Intermediate

### Q4. How does the "Transformer Engine" in H100 help LLM inference?

**Answer:**

The **Transformer Engine** is a software + hardware combination introduced with Hopper (H100) targeting transformer architectures specifically.

**Core idea:** Use the lowest precision the model can tolerate at each layer, dynamically. Different layers (and even different tensors within a layer) have different sensitivity to precision loss. The engine analyses statistics in flight and chooses FP16, BF16, or FP8 per operation.

**Components:**

1. **FP8 tensor cores.** New hardware support for FP8 multiply-accumulate, doubling throughput over BF16. Two FP8 variants: E4M3 (more precision, less range — for activations) and E5M2 (more range, less precision — for gradients).

2. **Per-tensor scaling.** Each FP8 tensor has an associated scale factor stored in higher precision. Before quantising to FP8, the tensor is divided by the scale; on dequantisation, multiplied back. The scale is updated in real time based on observed values.

3. **Software runtime.** A library that auto-detects which layers are FP8-safe and which need BF16, manages scaling factors, and inserts the appropriate cast/scale ops.

4. **Integration with frameworks.** PyTorch and JAX have direct support via `transformer_engine` library. Switching a transformer from BF16 to mixed FP8/BF16 is often a one-line code change.

**Performance gain:**

- For LLM inference on H100, transformer engine typically delivers 2× speedup over BF16, sometimes more, with negligible accuracy loss.
- For training, similar gains for the matrix-multiply-bound parts.

**Why this matters:**

LLM inference is often **bandwidth-bound** when loading weights, not compute-bound. Halving the bytes per weight via FP8 doubles the effective bandwidth, which doubles throughput on token generation. Tensor core throughput goes up too, which helps the prefill phase of inference (compute-bound).

**Caveats:**

- Not all models tolerate FP8 cleanly. Some require careful per-layer tuning.
- The runtime overhead of computing scales and managing casts is real but small.
- Software support outside transformer_engine library is sparse.

**Interview insight:** Knowing about the Transformer Engine and FP8 quantisation is a sign of current ML systems engineering. Generic CUDA knowledge without this is dated for 2024+ deep learning workloads.

### Q5. What is "structured sparsity" in Ampere tensor cores, and how does it provide 2× speedup?

**Answer:**

**Structured sparsity** is a tensor core feature on A100 and later that exploits **2:4 sparsity** — a constraint that exactly 2 of every 4 consecutive weight values are zero.

**How it works:**

A weight matrix is "pruned" to satisfy the 2:4 pattern: 50% of weights are forced to zero, with the constraint that in every block of 4 consecutive weights, exactly 2 are zero.

The hardware tensor cores can skip the zero values. When multiplying a sparse weight matrix by a dense activation, it processes only the non-zero half, doubling throughput.

**Pre-conditions:**

1. **Pruning must satisfy the 2:4 pattern.** Random sparsity (50% but not in this regular pattern) doesn't help. Special pruning algorithms enforce the constraint.

2. **Compressed storage format.** The non-zero values are stored densely with a 2-bit-per-weight metadata indicating which positions in each 4-block are non-zero.

3. **Software support.** cuBLAS, cuDNN, CUTLASS all expose sparse-aware kernels. PyTorch via the `torch.sparse` SemiStructuredSparsity API.

**Performance:**

- 2× tensor core throughput on the sparse matrix-multiply.
- Approximately 50% memory bandwidth saving for the weights (since you store only the non-zeros plus metadata).
- The activations are still dense — only the weight side is sparse.

**Real-world result:** Models pruned to 2:4 sparsity, retrained briefly to recover accuracy, then deployed with sparse tensor cores typically run 1.5–1.8× faster end-to-end (the speedup is less than 2× because not all of inference time is in the sparse-matmul).

**Why 2:4 specifically:**

- Higher than 50% would lose too much accuracy without aggressive retraining.
- Lower (e.g., 25%) wouldn't give enough hardware speedup.
- The 4-element granularity matches the SIMD lane structure of tensor cores efficiently.
- Random sparsity is too irregular to accelerate without complex hardware.

**Adoption:**

Less widespread than tensor cores generally. The pruning + fine-tuning workflow is non-trivial, and many model authors don't bother. But for inference at scale (where the deployment cost matters), sparse models are increasingly common.

**Interview insight:** Structured sparsity is a niche but growing area. Familiarity signals you've gone beyond "tensor cores = fast matmul" into actual model optimisation work.

### Q6. What is "dynamic parallelism" in CUDA, and when is it useful?

**Answer:**

**Dynamic parallelism** lets a CUDA kernel launch other kernels from the device side, without returning to the host. Introduced with Kepler (CC 3.5+).

**Without it:**

```cuda
// Host code
kernel_a<<<...>>>();         // launch A
cudaDeviceSynchronize();      // wait
kernel_b<<<...>>>();         // launch B based on A's result
```

The host has to wait for A, look at its result, and decide what B to launch. This adds host-device round-trip latency.

**With dynamic parallelism:**

```cuda
__global__ void parent_kernel() {
    int tid = threadIdx.x;
    // Each thread can launch a child kernel
    if (tid < 10) {
        child_kernel<<<grid, block>>>(input + tid);
    }
}
```

The parent kernel runs, decides what child work to do, and launches children directly. No host involvement.

**Use cases:**

1. **Recursive algorithms.** Tree traversals, adaptive mesh refinement, recursive partitioning. Each level launches kernels for the next level.

2. **Data-dependent work decomposition.** A kernel processes input, finds "interesting" regions, and launches sub-kernels just for those regions. Examples: graph algorithms with frontier expansion, particle methods with adaptive resolution.

3. **Avoiding host round-trips in tight loops.** Iterative solvers that need to launch many kernels in sequence can do so from the device, saving microseconds per iteration.

**Costs:**

1. **Overhead.** Launching a child kernel from the device is slower than launching from the host (the device must talk to the same scheduler the host uses, but with extra setup).

2. **Memory model.** Parent and child see the same global memory but with synchronisation requirements. `cudaDeviceSynchronize()` from device code waits for all child kernels.

3. **Resource pressure.** Child kernels compete with the parent for SM resources. A parent that launches many large children can exhaust hardware queues.

**When to use:**

- The decision to launch a child depends on data only known on the device.
- The host round-trip cost would dominate.
- The work has natural recursive structure.

**When NOT to use:**

- Data-parallel work that could be expressed as a single larger launch with appropriate indexing.
- Performance-critical code where launch overhead matters — host launches are usually faster per kernel.

**Modern alternative — graph capture:**

For static, repeated launches that the host can plan in advance, **CUDA graphs** are usually a better answer. Capture a sequence of kernels into a graph object, then launch the whole graph with one syscall. Much lower overhead than dynamic parallelism for fixed sequences.

Dynamic parallelism is for genuinely data-dependent launching that cannot be planned ahead.

---

## Advanced

### Q7. What is "distributed shared memory" (introduced in Hopper), and how does it help kernels span multiple SMs?

**Answer:**

**Distributed shared memory** (DSMEM) is a Hopper feature that lets threads in a **thread block cluster** access shared memory across multiple SMs as if it were one shared region.

**Background — thread block clusters:**

Hopper introduced a new level of the thread hierarchy: the **cluster**. A cluster is a group of cooperating thread blocks (typically 2–8) that are guaranteed to run on adjacent SMs (specifically, on the same GPC — graphics processing cluster, a group of ~10 SMs sharing a network).

**What DSMEM does:**

Within a cluster, the shared memory of each block is visible to threads in other blocks of the same cluster. A thread in block A can read from block B's shared memory, sync across the cluster, and continue.

**Why this matters:**

Pre-Hopper, shared memory was strictly per-block. Two blocks that needed to cooperate had to use global memory — slow and unsynchronisable without atomics.

With DSMEM, cooperation between blocks happens at shared-memory speed (~30-cycle latency, multi-TB/s bandwidth) instead of global-memory speed.

**Use cases:**

1. **Larger working sets that don't fit in one block's shared memory.** A 256 KB working set can be split across 4 blocks of 64 KB each, all sharing data via DSMEM.

2. **Multi-block reductions and scans.** Instead of a global-memory final stage, the cluster cooperates entirely in shared memory.

3. **Producer-consumer patterns** where one block produces data that another consumes, both within a cluster.

4. **Larger tile sizes for matrix multiplication.** Matmul kernels can tile bigger problems by spanning multiple SMs in a cluster.

**Mechanism:**

```cuda
__cluster_dims__(4, 1, 1)  // cluster of 4 blocks
__global__ void cluster_kernel() {
    auto cluster = cooperative_groups::this_cluster();
    extern __shared__ float local[];
    
    // Map another block's shared memory into our address space
    float *remote = cluster.map_shared_rank(local, peer_rank);
    
    // Read peer's shared memory
    float val = remote[threadIdx.x];
    
    cluster.sync();  // cluster-wide barrier
}
```

Each block in the cluster has its own shared memory; the `map_shared_rank` API exposes peer blocks' shared memory at well-defined addresses.

**Performance:**

DSMEM access is slower than local shared memory (a remote access has to go across the SM-to-SM interconnect) but much faster than global memory. Typical latencies:
- Local shared memory: ~30 cycles.
- Remote DSMEM (cluster peer): ~80–100 cycles.
- Global memory (HBM): ~400–800 cycles.

**Limitations:**

- Cluster size is hardware-limited (typically 8 blocks).
- All blocks in a cluster must launch together; if any can't be scheduled, the cluster waits.
- Reduces flexibility — clusters are inherently more constrained than independent blocks.

**Interview insight:** DSMEM and cluster-launch are 2022+ Hopper features. Knowing them signals you're tracking the cutting edge of NVIDIA hardware. Most "CUDA basics" courses don't cover them yet.

### Q8. Compare NVLink, NVSwitch, and PCIe for multi-GPU communication.

**Answer:**

**PCIe:**

- The standard interconnect between CPU and peripherals, including GPUs.
- PCIe Gen5 x16: ~64 GB/s bidirectional.
- High latency (microseconds) due to CPU root complex involvement.
- One PCIe link per GPU; multi-GPU communication routes through the CPU.

**NVLink:**

- NVIDIA's proprietary GPU-to-GPU interconnect (since Pascal).
- Direct GPU-to-GPU links, bypassing the CPU.
- Bandwidth has grown each generation:
  - NVLink 1 (Pascal): 80 GB/s per GPU pair
  - NVLink 2 (Volta): 300 GB/s
  - NVLink 3 (Ampere): 600 GB/s
  - NVLink 4 (Hopper): 900 GB/s
- Lower latency than PCIe.
- Used by GPUs in the same server for fast peer access.

**NVSwitch:**

- A multi-port NVLink switch chip introduced with DGX-2 (2018, V100 era).
- Allows all-to-all NVLink connectivity in a server.
- Without NVSwitch: GPUs have direct NVLink to *some* peers. Multi-hop traffic for others.
- With NVSwitch: every GPU has full bandwidth to every other GPU in the same server.
- DGX H100 (8 GPUs): 4 NVSwitch chips connecting all 8 H100s with 900 GB/s GPU-to-GPU.

**Use cases:**

| Workload | Best interconnect |
|---|---|
| Single GPU | PCIe (host transfer only) |
| Few GPUs, modest sharing | NVLink |
| Many GPUs, all-to-all (training) | NVSwitch |
| Multi-node | InfiniBand + GPUDirect RDMA |

**Why this matters for LLM training:**

A 70B-parameter model is too big to fit in any single GPU. Training shards the model across GPUs, with frequent communication between them (gradient exchange via all-reduce, activation transfer via all-to-all in MoE models). The interconnect between GPUs becomes the bottleneck.

- DGX H100 (8 H100s with NVSwitch): trains 70B-class models effectively.
- 8x H100 servers with PCIe-only connections: gradient exchange dominates runtime, training is slow.

For LLMs, **interconnect is as important as raw compute**.

**The 2024 frontier — NVLink Switch System:**

NVIDIA's GH200 NVL32 and Grace Blackwell NVL72 use external NVLink switches to connect 32 or 72 GPUs in a single coherent NVLink fabric. From the software perspective, all GPUs see each other as if they were in one server. Bandwidth and latency are dramatically better than the InfiniBand alternative for ultra-large model training.

**Interview insight:** Knowing the difference between NVLink, NVSwitch, and the multi-node fabric is essential for ML systems roles. The "compute is fast but the network is slow" axis is the dominant constraint on modern LLM training.

### Q9. Describe what "warp specialisation" is in CUDA, and when it improves performance.

**Answer:**

**Warp specialisation** is a kernel design pattern where different warps in the same block do different work. Some warps are dedicated to data movement (memory loads), others to compute. They communicate via shared memory.

**Motivation:**

A single warp doing both compute and memory loads has to interleave them — when waiting for a load, the warp scheduler hopes to find another warp to run. With many warps doing the same mixed work, this load-balancing is implicit.

But this implicit balance can be inefficient. Often, dedicating some warps entirely to "feeder" duty and others to compute creates a more efficient pipeline:
1. Feeder warps prefetch the next tile from global memory into shared memory.
2. Compute warps multiply the current tile from shared memory.
3. The two run in parallel, hiding memory latency completely.

**Example — pipelined matrix multiply:**

```cuda
__shared__ float buf[2][TILE];  // double buffering

if (warp_id == 0) {
    // Feeder warps
    while (more_tiles) {
        load_tile(buf[i % 2]);
        __syncthreads();  // signal compute warps
        i++;
    }
} else {
    // Compute warps
    while (more_tiles) {
        compute(buf[i % 2]);
        __syncthreads();  // wait for next tile
        i++;
    }
}
```

The double buffer (`buf[2]`) lets compute work on tile N while feeders load tile N+1. The two run in parallel as long as compute time ≈ load time.

**Benefits:**

1. **Latency hiding without massive occupancy.** Even with low occupancy, the explicit pipeline can be more efficient than relying on the warp scheduler.

2. **Better instruction mix.** Feeder warps issue mostly memory ops; compute warps issue mostly tensor core or ALU ops. Each saturates its own pipeline.

3. **Predictable performance.** The schedule is explicit; the hardware doesn't have to discover parallelism.

**When it helps:**

- Highly memory-bound kernels where load latency dominates.
- Kernels with strong producer-consumer patterns.
- High-end matrix multiply implementations (CUTLASS uses warp specialisation extensively).

**When it doesn't:**

- Simple kernels where the warp scheduler does fine on its own.
- Kernels with no clear feeder/compute split.
- Code that doesn't fit nicely into the explicit pipeline structure.

**Modern relevance:**

Hopper added **TMA (Tensor Memory Accelerator)** — dedicated hardware for asynchronous bulk loads from global to shared memory. With TMA, the "feeder" doesn't need a whole warp — TMA does the load asynchronously, and one warp can manage multiple in-flight loads. This is even more efficient than warp specialisation.

**Interview insight:** Warp specialisation is an advanced optimisation technique used in production matrix-multiply kernels (CUTLASS, cuBLAS). Knowing it exists and when it helps signals you've gone beyond textbook CUDA into real performance engineering.

### Q10. What is "PTX", and why does it exist between CUDA C++ and the GPU's machine code?

**Answer:**

**PTX (Parallel Thread Execution)** is NVIDIA's intermediate representation between CUDA C++ source code and the actual GPU machine code (SASS — Streaming ASSembly).

**The compilation pipeline:**

1. CUDA source (`.cu`) is compiled by `nvcc` to PTX.
2. PTX is a virtual ISA — text-based, similar in style to LLVM IR or assembly.
3. PTX is JIT-compiled or AOT-compiled to SASS for a specific GPU architecture.
4. SASS is the actual machine code that runs on the GPU.

**Why PTX exists:**

1. **Forward compatibility.** A PTX file compiled today can be JIT-compiled to SASS for a future GPU architecture, even one that didn't exist when the code was written. This is why CUDA binaries work across many GPUs.

2. **Architecture independence at distribution time.** A library author can ship one PTX binary that works on multiple GPU generations. The user's CUDA driver handles the JIT to their specific GPU.

3. **Optimisation level.** The PTX→SASS compiler can apply architecture-specific optimisations the higher-level compiler couldn't anticipate.

4. **Inline assembly.** Programmers can write inline PTX in CUDA C++ for performance-critical sections, accessing instructions or features the C++ compiler doesn't expose.

**The "fat binary" model:**

`nvcc` can produce a fat binary containing both:
- **PTX** for forward compatibility (JIT to future architectures).
- **SASS** for known target architectures (no JIT cost at startup).

You specify targets with `-gencode arch=compute_80,code=sm_80` etc. A binary with PTX + multiple SASS targets covers many GPUs efficiently.

**JIT compilation cost:**

The first time a CUDA program runs on a GPU it has only PTX for, the driver JIT-compiles to SASS — this can take significant time (seconds for a complex program). Subsequent runs use the cached SASS from `~/.nv/ComputeCache`. To avoid first-run latency, ship pre-compiled SASS for known target architectures.

**Inline PTX example:**

```cuda
__global__ void kernel() {
    int laneid;
    asm("mov.u32 %0, %%laneid;" : "=r"(laneid));
    // laneid is now the calling thread's lane index
}
```

Some intrinsics (`__laneid()`, `__activemask()`, etc.) are wrappers around inline PTX. For others, you write the PTX directly.

**SASS — the actual machine code:**

SASS is undocumented (NVIDIA doesn't publish a spec). The closest you get is reading it via `cuobjdump --dump-sass`. Production performance work sometimes requires understanding SASS to confirm the compiler did what you expected.

**Interview insight:** A candidate who knows about PTX, fat binaries, and the JIT cost is operating at the toolchain level. Candidates who only know "compile with nvcc" miss the architecture-versioning story that's central to deploying CUDA at scale.
