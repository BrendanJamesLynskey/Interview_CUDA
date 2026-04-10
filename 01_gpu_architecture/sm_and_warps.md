# Streaming Multiprocessors and Warps — Interview Questions

**Subject:** CUDA / GPU Architecture
**Topic:** SM, Warp, SIMT, Warp Scheduler
**Difficulty tiers:** Fundamentals / Intermediate / Advanced

---

## Fundamentals

### Q1. What is a streaming multiprocessor (SM) in an NVIDIA GPU?

**Answer:**

A **streaming multiprocessor (SM)** is the basic unit of execution in an NVIDIA GPU. A modern GPU contains many SMs (80+ on an A100, 132 on an H100). Each SM is independent and can execute its own code in parallel with other SMs.

**Contents of a modern SM (e.g., A100/H100):**

1. **Warp schedulers** (4 per SM) — each issues instructions to execution units each cycle.
2. **Execution units** — integer ALUs, FP32 cores (the "CUDA cores"), FP64 cores (fewer), tensor cores for matrix math, special function units (SFUs) for transcendentals, load/store units.
3. **Register file** — 256 KB per SM on A100, split between the threads currently resident.
4. **Shared memory / L1 cache** — 192 KB unified SRAM on A100, configurable between shared memory and L1 cache.
5. **Texture units and texture caches** — legacy name; now used for any read-only data.
6. **Warp context storage** — holds the state (PC, active mask, registers) for up to 64 warps concurrently.

**SM vs CPU core comparison:**

- A CPU core runs a single thread (or two with SMT) with extensive out-of-order execution and large caches per thread.
- An SM runs 64 warps × 32 threads = up to 2048 threads concurrently, trading per-thread performance for massive parallelism.
- The CPU has 1 MB of L2 per core; the SM has ~192 KB of local SRAM for 2048 threads — much less per thread.
- The CPU hides latency with out-of-order execution; the SM hides latency by switching between warps.

**Utilisation:**

An SM is useful only to the extent that it's been given enough threads to keep its scheduler fed. A kernel launching 32 threads uses 1/64 of an SM's capacity. Production kernels typically launch thousands to millions of threads to fill all SMs with multiple warps each.

### Q2. What is a warp?

**Answer:**

A **warp** is a group of 32 consecutive threads that execute together on an SM in lockstep. All 32 threads share a single program counter — they execute the same instruction at each cycle, operating on different data (SIMT = Single Instruction, Multiple Threads).

**Why 32:**

NVIDIA chose 32 as the warp size in the original G80 (2006) and has kept it ever since. It's a balance between:
- **Control overhead:** Larger warps amortise scheduling cost but become rigid. Smaller warps have more flexibility but higher scheduler pressure.
- **Memory transaction size:** 32 threads reading 4 bytes each = 128 bytes = one cache line. Natural for coalesced memory access.
- **Hardware simplicity:** SMs are built around 32-wide execution (though narrower in earlier architectures).

**Warp execution model:**

1. The SM's scheduler selects a ready warp (one whose operands are available and execution unit is free).
2. Issues the warp's current instruction to all 32 threads simultaneously.
3. Each thread executes with its own registers, but the opcode is shared.
4. Writes go to each thread's own destination register.

**Active mask:**

If some threads in the warp have branched differently (divergent control flow), only the threads on the "current path" are enabled. The inactive threads' results are discarded. Both sides of a branch must execute serially — there is no way to "skip" the inactive half.

**Example — divergent branch:**

```cuda
if (threadIdx.x < 16) {
    foo();
} else {
    bar();
}
```

The warp executes `foo()` with threads 0–15 active, then executes `bar()` with threads 16–31 active. Total time: foo + bar, not max(foo, bar). This is **warp divergence** and is one of the main performance pitfalls in CUDA.

**Modern wrinkle — Independent Thread Scheduling (Volta+):**

Starting with Volta (2017), each thread has its own program counter and call stack. This allows more flexible divergence patterns (like threads acquiring locks) without hanging, but does not remove the performance cost — divergent paths still execute serially within the warp.

### Q3. What is the difference between a warp and a block?

**Answer:**

- **Warp:** 32 threads. Hardware scheduling unit. Executes in lockstep on an SM. Fixed size.

- **Block (or CTA, Cooperative Thread Array):** A user-specified group of threads that share shared memory and can synchronise with `__syncthreads()`. Programmer-chosen size, usually between 64 and 1024 threads.

**Relationship:**

A block is partitioned into warps by the hardware. A 128-thread block = 4 warps. A 256-thread block = 8 warps. A 1024-thread block = 32 warps.

All warps of a block live on the same SM for the block's lifetime. They share:
- The SM's register file (divided among the warps).
- The block's shared memory allocation.
- The SM's L1 cache.

Warps of the same block can communicate via shared memory. Warps of different blocks cannot (except via global memory, which is slow and has no built-in synchronisation between blocks of the same kernel launch).

**Block size choice:**

- **Too small** (e.g., 32 threads): One warp per block. Can only have a few blocks per SM, limiting occupancy.
- **Too large** (e.g., 1024 threads): Hits register or shared memory limits. Fewer blocks per SM, less flexibility in scheduling.
- **Typical sweet spot:** 128–512 threads per block. A multiple of 32 always (otherwise you waste threads in the last warp).

**Grid size:**

The total number of blocks for a kernel launch. Typically chosen so that the total thread count matches the work (one thread per output element for embarrassingly parallel kernels). The CUDA runtime distributes blocks across SMs — more blocks than SMs means multiple blocks per SM, enabling latency hiding by scheduling around stalled warps.

---

## Intermediate

### Q4. What is SIMT, and how does it differ from classic SIMD?

**Answer:**

**SIMT (Single Instruction, Multiple Threads)** is NVIDIA's execution model. An SM issues one instruction per cycle that is executed simultaneously by all 32 threads of a warp, each operating on its own data and using its own registers.

**Classic SIMD (Single Instruction, Multiple Data)**, as in x86 AVX or ARM NEON, has one register file with wide vector registers. A single instruction operates on multiple lanes within one vector register, shared by one thread.

**Key differences:**

| Property | SIMD | SIMT |
|---|---|---|
| Thread abstraction | One thread, wide registers | Many threads, scalar registers per thread |
| Branching | Hard — predication or scalar fallback | Natural — each thread can branch, at performance cost |
| Memory access | Thread issues vector loads | Each thread issues scalar loads; hardware coalesces 32 into one transaction |
| Programmer model | "I'm writing vector code" | "I'm writing scalar code that runs in parallel" |

**The SIMT advantage:**

1. **Ergonomics.** Writing CUDA feels like writing sequential code — each thread handles one element. The parallelism is implicit. Writing SIMD feels like writing vector code with explicit lane management.

2. **Divergent control flow.** SIMT handles branches by masking inactive threads. SIMD has no thread concept; the programmer must manually predicate.

3. **Automatic coalescing.** 32 threads reading 32 adjacent addresses become one memory transaction. The hardware knows these are separate threads and merges them.

**The SIMT performance gotcha:**

Divergence. When threads in the same warp take different branches, the warp executes both paths serially. In SIMD code, this is explicit — you see the masked operations. In SIMT code, it's hidden — your "parallel" code might secretly be running serially within warps.

**Why this matters in interviews:**

A candidate who understands that SIMT is "SIMD under the hood, with a thread-level programming abstraction on top" has a correct mental model. Candidates who think CUDA threads are "just like CPU threads" miss the warp effect and write divergent code without realising it.

### Q5. What is the warp scheduler and how does it hide memory latency?

**Answer:**

Each SM has multiple **warp schedulers** (4 on A100 and H100). Each scheduler holds a pool of resident warps and each cycle picks one to issue an instruction from.

**Selection criteria:**

1. **Operands ready.** The warp's next instruction must have its source operands available — registers not waiting on a load, special functions, etc.
2. **Execution unit available.** The required execution unit (FP32, FP64, tensor core, etc.) must be free.
3. **Scheduling policy.** Round-robin, oldest-first, or more sophisticated — the exact policy is hardware-internal.

**Latency hiding:**

A global memory load can take 400+ cycles. If a thread issues a load and then uses the result immediately, it would stall. On a CPU, the out-of-order engine looks for independent instructions to hide the stall.

On a GPU, the hardware doesn't do OoO within a thread — it switches warps. When one warp issues a load, the scheduler immediately picks a different warp whose operands are ready. That warp makes progress. When the first warp's load completes, it becomes ready and re-enters the scheduler's pool.

**Example:**

- SM has 8 warps resident.
- All 8 are doing the same "load, add, store" kernel.
- At cycle 0, warp 0 issues the load. It's now stalled for 400 cycles.
- At cycle 1, warp 1 issues its load. Also stalled.
- Cycles 2–7: warps 2–7 issue theirs.
- Cycle 8: all 8 warps have loads in flight. No warp is ready.
- Cycles 8–400: scheduler has nothing to do. SM idle.

This shows that 8 warps isn't enough to hide a 400-cycle load. Rule of thumb: you need (latency / issue period) warps to fully hide the latency. For 400 cycles latency and 1-cycle issue, that's 400 warps — far more than a single SM can hold.

**Reality — you rarely have enough warps:**

Most kernels don't fully hide latency; they just hide most of it. Increasing **occupancy** (the fraction of max warps the SM is running) usually helps, up to the point where you're compute-bound instead of latency-bound.

**Occupancy formula:**

occupancy = (active warps per SM) / (max warps per SM)

Max warps per SM is 64 on A100/H100. Active warps depend on register usage per thread, shared memory per block, and block size.

### Q6. Describe warp divergence and give two examples of how to avoid it.

**Answer:**

**Warp divergence** occurs when threads in the same warp take different branches of a conditional, forcing the warp to execute both paths serially. Performance cost: the warp spends time on each path as if running them sequentially, while only the threads on the current path are productive.

**Why it matters:**

A kernel that looks "parallel" may secretly be running 16-way or 2-way serial if its warps diverge on every conditional. Classic example: a function that handles different "types" of data in a big switch statement — if the types are mixed within a warp, the warp executes every case in sequence.

**Example of severe divergence:**

```cuda
__global__ void bad_kernel(int *data, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid % 2 == 0) {
        // path A
        data[tid] = complex_computation_A(tid);
    } else {
        // path B
        data[tid] = complex_computation_B(tid);
    }
}
```

Within each warp (32 threads), 16 threads take path A and 16 take path B. Both paths execute serially. Total time: A + B.

**Fix 1 — reorganise threads so branches align with warp boundaries:**

Instead of even/odd threads, separate the workload into two kernel launches:
- Launch 1: threads handling "even" elements.
- Launch 2: threads handling "odd" elements.

Each launch has uniform control flow within its warps. Effective 2× throughput compared to the divergent version.

**Fix 2 — branch on block index, not thread index:**

```cuda
__global__ void better_kernel(int *data_even, int *data_odd, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (blockIdx.x % 2 == 0) {
        data_even[tid] = complex_computation_A(tid);
    } else {
        data_odd[tid] = complex_computation_B(tid);
    }
}
```

Now the branch is uniform within a block (and thus within all its warps). Divergence is eliminated at block granularity instead of thread granularity.

**Fix 3 — use predication for short branches:**

If both branches are a single instruction, the compiler will use predication (execute both, mask the unused result). No divergence cost. Only works for very short branches.

**When divergence is unavoidable:**

- Data-dependent branching on arbitrary input (e.g., tree traversal with irregular structure). Inevitable but usually a small fraction of total cycles.
- Boundary conditions at the edge of arrays. One or two divergent iterations are fine.

**Profiling divergence:**

Nsight Compute reports the "warp execution efficiency" — the fraction of threads active in each issued instruction. 100% means no divergence; 50% means on average half the threads are idle. Aim for >90% on hot kernels.

---

## Advanced

### Q7. What is "Independent Thread Scheduling" in Volta+, and why was it introduced?

**Answer:**

Before Volta (introduced 2017), all threads in a warp shared a single program counter. This "lockstep" model was conceptually simple but caused problems with certain divergent patterns, particularly when threads needed to synchronise at different points.

**Classic deadlock (pre-Volta):**

```cuda
__shared__ int lock;
// Thread 0: acquires lock
if (threadIdx.x == 0) {
    while (atomicCAS(&lock, 0, 1) != 0) { /* spin */ }
}
// Thread 1: waits for thread 0 to release
if (threadIdx.x == 1) {
    while (lock == 0) { /* spin */ }
}
```

Pre-Volta, this would **deadlock**. Here's why:

1. Warp executes thread 0's path first. Thread 0 takes the lock, enters the critical section.
2. Warp now needs to execute thread 1's path. Thread 0 waits at the reconvergence point.
3. But thread 1 is spinning waiting for thread 0 to release. Thread 0 can't release because the warp hasn't finished thread 1's path yet.
4. Stuck forever.

With lockstep execution, the warp cannot interleave threads 0 and 1 — it must finish one before starting the other.

**Volta's fix:**

**Independent Thread Scheduling** gives each thread its own program counter and call stack. The hardware can interleave threads in a warp, including executing some threads from each branch arm in a fine-grained manner. The scheduler can pause thread 0 at the reconvergence point, let thread 1 progress, and then reactivate thread 0 when the lock is released.

**Important caveat — still SIMT:**

Divergent paths still execute serially in terms of clock cycles. Volta doesn't magically make branches free. It only removes the correctness pitfall of certain synchronisation patterns that would hang on Pascal.

**New rule — use `__syncwarp()`:**

With independent thread scheduling, warp-level intrinsics like `__shfl_sync()`, `__ballot_sync()`, and `__syncwarp()` now require an explicit mask parameter. The compiler no longer assumes the warp is implicitly synchronised; programmers must say which threads should participate.

Pre-Volta code using the old unmasked intrinsics still works but is deprecated.

**Practical impact:**

- **Locks and producer-consumer within a warp:** Now work correctly.
- **Warp-level reductions and scans:** Must use `*_sync` variants with the mask.
- **Performance:** Identical for well-written code. Divergent patterns are still slow.

### Q8. How many warps per SM does a modern GPU (e.g., H100) support, and what limits the achievable occupancy?

**Answer:**

An H100 SM supports up to **64 resident warps** concurrently = 64 × 32 = **2048 threads per SM**.

"Resident" means they're loaded on the SM with register allocations and shared memory — not necessarily all executing this cycle. The scheduler picks up to 4 warps per cycle across its 4 warp schedulers.

**Achievable occupancy limits:**

1. **Register pressure.** Each SM has 256 KB of registers, or 65,536 32-bit registers. A thread using 64 registers allows 65,536 / 64 = 1024 threads (32 warps) per SM — half the max.

   A thread using 128 registers allows 512 threads (16 warps) — one-quarter.

   To hit max occupancy (2048 threads), each thread can use at most 32 registers.

2. **Shared memory per block.** Each SM has 192 KB (A100) or 228 KB (H100) of shared memory, shared between blocks. A block using 48 KB of shared memory limits the SM to 4 blocks. If each block has 256 threads, that's 4 × 256 = 1024 threads = 32 warps (50% occupancy).

3. **Thread block size and count.** The SM has a maximum number of blocks (32 on A100). Small blocks (e.g., 64 threads) hit this limit: 32 blocks × 64 threads = 2048 threads — OK, exactly fills the SM. But 32 blocks × 32 threads = 1024 threads = 50% occupancy. Use larger blocks if the block count is the limit.

4. **Kernel resource usage.** Compiler register usage varies per kernel. The `--ptxas-options=-v` flag shows registers per thread and shared memory per block at compile time. `__launch_bounds__` tells the compiler to limit registers to meet a target occupancy.

**Does higher occupancy always help?**

Not necessarily. Occupancy is the means, not the end — it exists to hide latency. If you can hide latency with 25% occupancy (because of aggressive instruction-level parallelism in each thread or independent memory requests), pushing for 100% adds no benefit and may hurt if it forces spilling of registers.

**Compute-bound vs memory-bound:**

- **Memory-bound:** High occupancy usually helps. More warps = more memory requests in flight = better bandwidth utilisation.
- **Compute-bound:** Moderate occupancy (25–50%) is often enough. Beyond that, more warps just means fighting over the same execution units.

**Profiling:** Nsight Compute reports achieved occupancy vs theoretical. If they match, you're hitting the structural limit. If achieved is much lower, investigate stall reasons (load/store queue, waiting on barriers, etc.).

### Q9. Explain what happens when a warp issues a global memory load from uncoalesced addresses.

**Answer:**

**Coalesced access** means that the 32 threads in a warp access 32 consecutive 4-byte words (or 16 consecutive 8-byte words, etc.) forming a 128-byte contiguous region. The hardware services this as **one memory transaction** — a single 128-byte cache line load.

**Uncoalesced access** means the threads are accessing scattered addresses. The hardware must do multiple transactions to service the warp's load.

**Worst case — 32 random addresses:**

Each thread accesses a different 128-byte cache line. The memory subsystem must issue **32 separate transactions**, one per unique cache line. The warp's memory latency is serialised over all 32, and the effective bandwidth is 1/32 of coalesced.

**Calculation — bandwidth effect:**

- Peak bandwidth (A100 HBM2e): ~1550 GB/s.
- Coalesced: each warp transaction reads 128 bytes. 1550 × 10^9 / 128 = ~12 billion warp-transactions/sec.
- Uncoalesced (32-way): each warp does 32 transactions, each still 128 bytes (but only 4 bytes are used). Effective useful bandwidth = 1550 / 32 ≈ 48 GB/s.

Uncoalesced access is **30× slower** in terms of effective bandwidth. On a bandwidth-bound kernel, that's the difference between 30 ms and 1 second.

**Intermediate cases:**

- **32 addresses in 2 cache lines:** 2 transactions. 2× slower than coalesced.
- **32 addresses in 4 cache lines:** 4 transactions. 4× slower.

**Causes of uncoalesced access:**

1. **Array-of-structures (AoS) layout.** If each thread reads `struct{a, b, c, d} arr[tid]`, thread 0 reads fields at offset 0; thread 1 at offset 16; thread 2 at offset 32; etc. The bytes accessed are not contiguous.

2. **Strided access.** Thread i accesses `arr[i * stride]` with stride > 1.

3. **Random access.** Thread i accesses `arr[indices[i]]` where `indices` is unpredictable.

**Fixes:**

1. **Use structure-of-arrays (SoA).** Store fields in separate arrays. Thread i reads `a[i]`, `b[i]`, `c[i]`, `d[i]` — each fully coalesced.

2. **Transpose the access.** If threads naturally want rows but data is column-major, swap. Often a one-time cost pays for many accesses.

3. **Shared memory staging.** Load a block of data into shared memory cooperatively (coalesced), then access it from shared memory in whatever pattern is needed (uncoalesced in shared memory is cheap, if bank-conflict-free).

4. **Gather via texture memory.** Texture cache is optimised for random 2D access patterns and can outperform global-memory gather for certain workloads.

**Profiling uncoalesced access:**

Nsight Compute's "memory workload analysis" shows the ratio of transactions to requests. A fully coalesced kernel has 1 transaction per warp-request. A 32-way uncoalesced kernel has 32.

### Q10. What are tensor cores and why are they critical for modern deep learning workloads?

**Answer:**

**Tensor cores** are specialised execution units inside NVIDIA SMs (since Volta, 2017) that perform small matrix multiply-accumulate operations in a single instruction. They exist to accelerate the dense matrix math that dominates deep learning.

**Core operation:**

A tensor core computes `D = A × B + C`, where A, B, C, D are small matrices — typically 4×4, 8×8, or 16×16 depending on the precision and generation. The entire operation happens in 1 or a small number of clock cycles.

**Throughput advantage:**

On an A100, each tensor core delivers 256 FP16 FMA operations per cycle. With 4 tensor cores per SM and 108 SMs, the whole chip can do ~19.5 TFLOPs of FP16 matrix multiply at the rated clock. Compared to FP32 CUDA core throughput of ~19.5 TFLOPs, tensor cores on FP16 matrix math are approximately **8× faster**.

On an H100 with FP8 tensor cores: ~1000 TFLOPs — another 8× faster than FP16. For deep learning inference and training, this is the dominant performance axis.

**Supported data types by generation:**

- **Volta V100:** FP16 × FP16 = FP32 accumulate.
- **Turing T4:** Added INT8, INT4.
- **Ampere A100:** TF32 (19-bit float, replacing FP32 for training), BF16, FP16, INT8, INT4.
- **Hopper H100:** FP8 (both E4M3 and E5M2 variants), plus all previous types.
- **Blackwell B100:** FP4, plus transformer-specific optimisations.

Each generation has added lower-precision types, doubling throughput at each halving of precision.

**Why deep learning uses them:**

Deep learning is dominated by dense matrix multiplications:
- **Forward pass:** activations × weights.
- **Backward pass:** gradients × weights, activations × gradients.
- **Attention:** Q × K^T, then that × V.

These are the exact shapes tensor cores are built for. A transformer model running on tensor cores is 5–10× faster than the same model running on CUDA cores, and the gap keeps widening with each GPU generation.

**Using them from CUDA:**

1. **cuBLAS / cuDNN:** Call `cublasSgemm` with tensor-core-eligible parameters (matrix sizes that are multiples of 8 or 16, aligned data, supported precisions). The library picks a tensor-core kernel automatically.

2. **`wmma` API:** `#include <mma.h>` gives direct access to warp-level matrix operations. Load a tile into a fragment, multiply-accumulate, store the result. Painful to use directly but gives maximum control.

3. **CUTLASS:** NVIDIA's open-source template library for writing tensor-core kernels. Many ML frameworks use CUTLASS under the hood.

**Constraints:**

1. **Alignment and sizes.** Tensor cores want matrix dimensions that are multiples of the tile size (8 or 16). Odd sizes must be padded.

2. **Precision trade-offs.** Lower precision = higher throughput but also lower accuracy. Mixed precision training uses FP16 or BF16 for matmul and FP32 for accumulations to balance speed and correctness.

3. **Memory bandwidth can become the bottleneck.** Tensor cores consume data so fast that feeding them via global memory loads is hard. Good tensor core kernels use shared memory and aggressive data reuse.

**Interview insight:** A candidate who knows tensor cores exist, can name the supported precisions, and understands when kernels are tensor-core-eligible (matrix dimensions, types, alignment) shows they work in modern GPU programming, not just legacy CUDA. Deep learning framework maintainers spend most of their performance work on tensor core utilisation.
