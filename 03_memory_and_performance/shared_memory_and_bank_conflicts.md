# Shared Memory and Bank Conflicts — Interview Questions

**Subject:** CUDA Performance
**Topic:** Shared Memory Layout, Banks, Padding, Conflict Avoidance
**Difficulty tiers:** Fundamentals / Intermediate / Advanced

---

## Fundamentals

### Q1. What is a "shared memory bank" and how many are there?

**Answer:**

NVIDIA shared memory is divided into **32 parallel banks**. Each bank can serve one read or write per cycle. Because there are 32 banks (matching the warp size), the warp can access up to 32 different banks simultaneously — one per thread — for one cycle's worth of work.

**Bank addressing:**

For a 4-byte word, bank index = `(byte_address / 4) % 32`. So:
- `shmem[0]` is in bank 0
- `shmem[1]` is in bank 1
- ...
- `shmem[31]` is in bank 31
- `shmem[32]` is in bank 0 again (wrap)
- `shmem[33]` is in bank 1
- ...

**Bank conflict:**

A **bank conflict** occurs when two or more threads in the same warp access different addresses in the same bank in the same instruction. The hardware serialises them — if two threads conflict, the access takes 2 cycles instead of 1; if four conflict, 4 cycles; up to 32-way conflict for 32 cycles.

**Special case — broadcast:**

If all threads in the warp access the same address (or any subset of threads access the same address as another thread), that's NOT a conflict — it's a broadcast, served in 1 cycle. Bank conflict only happens when threads access *different* addresses *in the same bank*.

**Pre-Volta complications:**

Before Volta, half-warps were the access granularity. Bank conflicts were per half-warp. Modern (Volta+) GPUs treat the full warp uniformly.

**Why 32 banks:**

The warp size is 32 threads. Matching the bank count allows full parallelism — every thread can read its own bank in one cycle. If banks were fewer, the warp would always have conflicts; more banks would be wasted hardware.

### Q2. Show an example of a bank conflict and how to fix it.

**Answer:**

**Example: 2D shared memory array, column access:**

```cuda
__shared__ float tile[32][32];

// All threads of a warp access tile[*][threadIdx.x]
float val = tile[threadIdx.y][threadIdx.x];   // OK — different y, same x... wait, depends
```

Actually, let's think more carefully. Suppose `blockDim = (32, 1, 1)` and `tile[32][32]`. Each row is 32 floats = 128 bytes = 32 banks worth.

**Coalesced row access (no conflict):**

```cuda
float val = tile[0][threadIdx.x];
// thread 0 → tile[0][0] → bank 0
// thread 1 → tile[0][1] → bank 1
// ...
// thread 31 → tile[0][31] → bank 31
// All different banks. No conflict.
```

**Strided column access (conflict):**

```cuda
float val = tile[threadIdx.x][0];
// thread 0 → tile[0][0] at offset 0  → bank 0
// thread 1 → tile[1][0] at offset 128 → bank 0 (128/4 % 32 = 0)
// thread 2 → tile[2][0] at offset 256 → bank 0
// ...
// All threads access bank 0. 32-way conflict! 32× slower than ideal.
```

**Fix — pad the array:**

```cuda
__shared__ float tile[32][33];  // 33 columns instead of 32

float val = tile[threadIdx.x][0];
// thread 0 → tile[0][0] at offset 0  → bank 0
// thread 1 → tile[1][0] at offset 132 → bank 1 (132/4 % 32 = 33 % 32 = 1)
// thread 2 → tile[2][0] at offset 264 → bank 2
// ...
// All different banks. No conflict.
```

The extra column shifts each row by one bank, so vertical access pattern lands on different banks.

**Why 33 specifically:**

We want consecutive rows to have a "shift" of 1 bank. Each row is now 33 floats = 132 bytes. 132/4 = 33 4-byte words. 33 mod 32 = 1. So row N starts in bank N mod 32. Vertical access through column 0 hits banks 0, 1, 2, 3, ... perfectly.

This costs one extra column per row — for 32×32 = 1024 elements + 32 padding = 1056 instead of 1024. ~3% memory overhead for 32× speedup.

**General padding rule:**

For a 2D shared memory array `tile[H][W]` accessed column-wise, pad W to W+1 (or any value where (W+1) and 32 share no large factor). This shifts the bank pattern between rows.

**Common scenarios:**

1. **Matrix transpose.** Reads rows (coalesced) and writes columns (would conflict without padding).
2. **Convolution stencils.** Reading neighbours involves strided access.
3. **FFT bit-reverse permutations.** Often hits power-of-two strides that pathologically conflict.

### Q3. What is "broadcast" in shared memory, and why is it not a conflict?

**Answer:**

A **broadcast** happens when multiple threads in a warp read the **same address**. The hardware detects this and serves all readers from a single read of the bank, in one cycle.

**Example:**

```cuda
__shared__ float scale[32];

// All threads read scale[0]
float val = scale[0];
```

Bank 0 is read once. The value is broadcast to all 32 threads in the warp. **One cycle.**

**Why this isn't a conflict:**

A bank conflict happens when threads read *different* addresses in the same bank. Reading the *same* address is the broadcast case — the hardware can serve them all from one access because they all need the same byte.

**Multi-broadcast:**

Several distinct broadcasts within a warp also work efficiently. If 16 threads read `scale[0]` and 16 threads read `scale[5]`, that's two broadcasts — one to bank 0, one to bank 5. Since they're different banks, no conflict. 1-cycle access.

**The conflict-vs-broadcast distinction:**

- **Conflict:** N threads, M distinct addresses in the same bank, M > 1 → M-way conflict, M cycles.
- **Broadcast:** N threads, 1 address (in any bank) → 1 cycle.
- **Mixed:** Some pairs conflict, others broadcast. Total cycles = max conflicts in any single bank.

**Use cases for broadcast:**

1. **Lookup tables shared across all threads.** Precompute coefficients into shared memory, all threads broadcast-read.

2. **Reduction tree.** At each step, threads read partial results from a shared location — often a broadcast pattern.

3. **Constant lookups in tight loops.** Per-warp constants in shared memory, broadcast-read each iteration.

**Comparison to constant memory:**

Constant memory is *also* optimised for broadcast (its hardware path serves uniform reads in one cycle). For uniform reads, constant memory and shared memory are similarly fast. But shared memory is per-block scratch space, while constant memory is read-only and globally accessible.

**Interview insight:** A candidate who explains the broadcast case shows they understand that "bank conflict" isn't just about banks — it's specifically about accessing different addresses within a bank. This is a common point of confusion.

---

## Intermediate

### Q4. How do you analyse a kernel for bank conflicts in Nsight Compute?

**Answer:**

Nsight Compute reports bank conflicts in the **Memory Workload Analysis** section under "Shared Memory".

**Key metrics:**

1. **`l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum`**: total shared memory load wavefronts (ideal = 1 per warp instruction).

2. **`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`**: number of additional cycles due to bank conflicts on loads.

3. **`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum`**: same for stores.

4. **`smsp__sass_average_data_bytes_per_wavefront_mem_shared`**: derived metric showing bank conflict severity.

**Reading the report:**

If a kernel with N shared memory accesses has X bank conflict cycles, the average serialisation factor is `(N + X) / N`. Ideally close to 1 (no conflicts). 1.5 means 50% extra time. 32 means full pathological 32-way conflicts.

**Source-level attribution:**

Nsight Compute's "Source / SASS view" shows which line of CUDA code contributed which bank conflicts. Critical for finding the offending access — particularly useful when the kernel has many shared memory accesses and only some are problematic.

**Example debug session:**

1. Run kernel with `ncu --metric l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum ./my_program`.
2. See conflict count.
3. If high, switch to source view: `ncu --section SourceCounters ./my_program`.
4. Examine the line-by-line breakdown.
5. Identify the offending access.
6. Apply padding or restructure access pattern.
7. Re-run and verify the conflicts are gone.

**Interview insight:** A candidate who can name the specific Nsight Compute metrics shows they've actually profiled CUDA kernels. Generic answers about "use the profiler" don't show this depth.

### Q5. What's the difference between 4-byte and 8-byte bank access modes?

**Answer:**

NVIDIA shared memory has two access modes for the bank size:

- **4-byte mode (default):** Each bank is 4 bytes wide. 32 banks × 4 bytes = 128 bytes per cycle.
- **8-byte mode:** Each bank is 8 bytes wide. 32 banks × 8 bytes = 256 bytes per cycle.

The mode is set via `cudaDeviceSetSharedMemConfig` (deprecated) or via launch attributes.

**Why 8-byte mode exists:**

Many high-performance kernels use `double` (8 bytes) or `float2` (8 bytes) as their natural element type. In 4-byte mode, every 8-byte access is split across 2 banks. In 8-byte mode, an 8-byte access fits in one bank, doubling the effective bandwidth for these data types.

**Example — double access:**

```cuda
__shared__ double data[32];
double val = data[threadIdx.x];
```

- **4-byte mode:** Each `double` spans 2 banks. Thread 0 reads banks 0+1, thread 1 reads banks 2+3, etc. 32 doubles = 64 banks worth of data, but only 32 banks exist — so 2-way conflict, 2 cycles.
- **8-byte mode:** Each `double` is one bank. Thread 0 reads bank 0, thread 1 reads bank 1, etc. No conflict, 1 cycle.

**Modern usage:**

The mode is per-stream or per-kernel, set via `cudaFuncSetSharedMemConfig`:

```cuda
cudaFuncSetSharedMemConfig(my_kernel, cudaSharedMemBankSizeEightByte);
```

For double-precision-heavy kernels, 8-byte mode is the right choice.

**Default:**

4-byte mode is the default because most workloads use 4-byte types (`float`, `int`).

**Limit:**

Modern GPUs (Volta+) have made the access pattern more flexible — not all "conflicts" cost the same as they used to. Still, the 8-byte mode is meaningful for double-heavy code.

**Interview insight:** This is an obscure optimisation. A candidate who mentions it for double-precision kernels shows real low-level CUDA tuning experience.

### Q6. Why does adding padding to shared memory arrays sometimes hurt performance?

**Answer:**

Padding eliminates bank conflicts but adds memory consumption. The downsides:

**1. Increased shared memory usage limits occupancy.**

Each SM has a fixed amount of shared memory (~100–228 KB). A kernel using 8 KB per block fits 12+ blocks per SM (depending on SM); 12 KB fits 8; 24 KB fits 4. More shared memory per block = fewer resident blocks = lower occupancy.

If padding raises a block's shared memory from 8 KB to 12 KB, occupancy drops from 12 blocks/SM to 8. The lost latency hiding may exceed the gain from eliminating bank conflicts.

**2. Cache pollution.**

Padding stores junk between useful data. When shared memory is mapped to L1 cache (or vice versa), the padding fills cache lines with unused bytes, lowering effective cache utilisation.

**3. Bigger working set per warp.**

Padded data takes more cache lines, reducing the number of useful elements per cache line.

**When padding is the right choice:**

- The kernel's access pattern would otherwise have severe bank conflicts (4-way+).
- Shared memory usage is well below the SM limit, so the increase doesn't hurt occupancy.
- The conflict cost is significantly higher than the occupancy cost.

**When padding is the wrong choice:**

- Conflict is mild (2-way) — the extra cycles may be cheaper than the occupancy loss.
- Shared memory is already a binding occupancy constraint.
- Alternative access patterns could eliminate conflicts without padding.

**Alternative — restructure access:**

Often you can change the access pattern instead of padding. For matrix transpose, swap the indices in the inner loop. For 2D stencil computations, rearrange threads to map naturally to coalesced rows.

**Profile both:**

The right answer depends on the kernel and the GPU. Profile padded and non-padded versions; pick the faster one. Don't trust intuition.

**Interview insight:** A candidate who pads automatically without questioning misses the trade-off. The right answer is "padding is one tool among several; profile to verify it helps".

---

## Advanced

### Q7. Show the canonical "padded shared memory transpose" kernel and explain its trade-offs.

**Answer:**

A common CUDA exercise: transpose a matrix using shared memory to avoid uncoalesced global writes.

**Naive transpose (uncoalesced writes):**

```cuda
__global__ void transpose_naive(float *out, const float *in, int N) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < N && y < N) {
        out[x * N + y] = in[y * N + x];   // write strided — uncoalesced
    }
}
```

The read is coalesced (consecutive `x` for fixed `y`), but the write is strided (consecutive `y` for fixed `x`, jumping by N each row). Performance is bad.

**Tiled transpose using shared memory:**

```cuda
#define TILE 32

__global__ void transpose_tiled(float *out, const float *in, int N) {
    __shared__ float tile[TILE][TILE];

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    // Coalesced read from global into tile
    if (x < N && y < N) {
        tile[threadIdx.y][threadIdx.x] = in[y * N + x];
    }
    __syncthreads();

    // Compute transposed output indices
    x = blockIdx.y * TILE + threadIdx.x;
    y = blockIdx.x * TILE + threadIdx.y;

    // Coalesced write from transposed tile into global
    if (x < N && y < N) {
        out[y * N + x] = tile[threadIdx.x][threadIdx.y];   // <<<--- bank conflict!
    }
}
```

Both global accesses are now coalesced — good. But the shared memory read `tile[threadIdx.x][threadIdx.y]` accesses column `threadIdx.y` of row `threadIdx.x`. Across the warp, threadIdx.x varies, so all threads access the same column. With `TILE = 32`, all 32 threads hit the same bank — **32-way bank conflict**.

**Padded version:**

```cuda
__shared__ float tile[TILE][TILE + 1];   // padded
```

Now each row is 33 floats. Column access (`tile[i][const]`) hits 32 different banks because consecutive rows shift by one bank position. Conflict eliminated.

**Performance comparison (typical A100):**

| Version | Bandwidth |
|---|---|
| Naive (uncoalesced writes) | ~150 GB/s |
| Tiled, no padding (32-way conflict) | ~600 GB/s |
| Tiled with padding | ~1300 GB/s |

The padded version is 2× faster than unpadded, and 8× faster than naive. The padding cost (33 vs 32 columns = 3% extra shared memory) is negligible.

**Trade-offs of this approach:**

1. **Shared memory size.** A 32×33 tile is 4224 bytes vs 4096 unpadded. Within an SM's budget.

2. **Two `__syncthreads()` per tile** — required to separate the read phase from the write phase. Overhead is small.

3. **Block size.** TILE × TILE = 1024 threads per block, the maximum on most GPUs. Limits how many blocks can be resident per SM (occupancy < 100%). For some GPUs, smaller tiles (e.g., 16x16 with 2x unrolling) may be better.

**Interview insight:** Padded transpose is a standard CUDA exercise. A candidate who can write it from memory and explain why the padding is necessary shows real CUDA programming experience. Bonus points for discussing alternatives (e.g., warp shuffles for very small transposes).

### Q8. What is "warp synchronous programming" and why is it discouraged on Volta+?

**Answer:**

**Warp synchronous programming** is a technique that exploits the lockstep execution of threads in a warp to skip explicit synchronisation. Pre-Volta, all threads in a warp shared one program counter, so writes by one thread were guaranteed to be visible to other threads in the same warp at the next instruction — no `__syncthreads` or `__threadfence` required.

**Pre-Volta example — warp-level reduction:**

```cuda
__shared__ float buf[64];

int tid = threadIdx.x;
buf[tid] = my_value;

// First reduction: 64 → 32 (across warps, needs sync)
__syncthreads();
if (tid < 32) buf[tid] += buf[tid + 32];

// Subsequent reductions: 32 → 16 → 8 → ... within one warp
// (No sync needed because warp is synchronous)
if (tid < 32) {
    buf[tid] += buf[tid + 16];
    buf[tid] += buf[tid + 8];
    buf[tid] += buf[tid + 4];
    buf[tid] += buf[tid + 2];
    buf[tid] += buf[tid + 1];
}
```

This works on pre-Volta because all 32 threads execute each line in lockstep. The `+= buf[tid + 16]` line happens after the previous one completed for all threads, so reads see the most recent writes.

**Why it breaks on Volta+:**

Volta introduced **Independent Thread Scheduling**: each thread has its own program counter. Threads in the warp can be at different points in the program, even when they're "in" the same warp. The lockstep guarantee is gone.

The above code may now race: thread 0 reads `buf[16]` while thread 16 is still on the previous line, having not yet written it.

**The fix — explicit `__syncwarp()`:**

```cuda
if (tid < 32) {
    buf[tid] += buf[tid + 16]; __syncwarp();
    buf[tid] += buf[tid + 8];  __syncwarp();
    buf[tid] += buf[tid + 4];  __syncwarp();
    buf[tid] += buf[tid + 2];  __syncwarp();
    buf[tid] += buf[tid + 1];  __syncwarp();
}
```

Each `__syncwarp()` ensures all 32 threads have completed the previous line before any move on. Correct on Volta+.

**Or use shuffles:**

```cuda
float val = my_value;
val += __shfl_xor_sync(0xffffffff, val, 16);
val += __shfl_xor_sync(0xffffffff, val, 8);
val += __shfl_xor_sync(0xffffffff, val, 4);
val += __shfl_xor_sync(0xffffffff, val, 2);
val += __shfl_xor_sync(0xffffffff, val, 1);
```

This uses warp shuffles, which are implicitly synchronised by their `_sync` variant. No shared memory, no barriers, much faster.

**Why was warp-synchronous code popular?**

Pre-Volta, it was a real optimisation: skipping `__syncthreads` saved cycles. Warp-internal reductions were 30–50% faster than equivalent block-level reductions.

Now with `__shfl_*` shuffles, this trick is unnecessary — shuffles are even faster than warp-synchronous shared memory and are correct on all architectures.

**Lesson:**

Code written before Volta that "just works" because of implicit warp synchrony is broken on modern GPUs. Always use explicit synchronisation or shuffles.

**Interview insight:** A candidate who recognises this as a Volta migration issue shows experience with the hardware evolution. They probably maintain or have ported codebases through this transition.

### Q9. Explain how to use shared memory as a software-managed cache, and when this beats relying on the L1 cache.

**Answer:**

Shared memory and L1 cache share the same physical SRAM on modern NVIDIA GPUs. The difference is who manages it: L1 is automatic (the hardware decides what to cache and evict), shared memory is explicit (the programmer decides what to load and when).

**When explicit shared memory wins:**

1. **Reuse pattern is known and structured.** The programmer knows exactly which data will be reused, so explicit management is more precise than automatic LRU. Matrix multiply is the canonical case: each loaded tile is reused N times in the inner loops.

2. **L1 doesn't fit the working set.** If the program touches many cache lines per iteration, L1 evicts useful data before reuse. Shared memory holds the data as long as the programmer wants.

3. **Multiple threads need the same data.** Shared memory has a single copy accessible by all threads in a block. L1 might hold the same data multiple times (once per cache line, regardless of who originally loaded).

4. **Strict bandwidth requirements.** Shared memory's 32-bank structure is faster than L1 cache hits. For inner loops accessing reused data, shared memory is ~30% faster than L1 hits.

5. **Avoiding cache pollution.** Explicit shared memory doesn't pollute L1 with the working set, leaving L1 free for other data (e.g., constants, sparse loads).

**When relying on L1 wins:**

1. **Irregular access patterns** — graph traversal, hash lookups. L1 catches the patterns the programmer can't predict.

2. **One-shot data.** Data read once and discarded. No reuse to manage; just rely on whatever L1 hit happens.

3. **Code simplicity.** L1 requires no programmer effort. Shared memory adds complexity (declare arrays, load, sync, use, sync, repeat).

4. **Streaming patterns.** Long sequential reads benefit from L1's hardware prefetching, which shared memory doesn't do.

**Example — matrix multiply:**

```cuda
__global__ void matmul(float *A, float *B, float *C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    // Each tile of A and B is loaded once and used TILE times
    // by TILE threads. Total reuse: TILE × TILE per loaded element.
    // Shared memory makes this reuse explicit and conflict-free.
    
    // Without shared memory: each thread would re-read each element of
    // A and B from L1. L1 would handle some of the reuse, but evictions
    // would force re-fetching. Performance is 30-50% worse than tiled.
}
```

The tiled version typically achieves 80–90% of peak HBM bandwidth on matrix multiply. The naive version (no shared memory, rely on L1) achieves 30–40%.

**Interview insight:** A candidate who can describe when to choose explicit shared memory over L1 reliance — and identifies matrix multiply as the canonical example — shows understanding of the dual purpose of the SM's SRAM pool.

### Q10. What are "shared memory atomics", and how do they compare to global memory atomics?

**Answer:**

CUDA supports atomic operations on shared memory as well as global memory. The same intrinsics work: `atomicAdd`, `atomicMin`, `atomicMax`, etc.

**Performance:**

| Operation | Latency (uncontended) | Latency (high contention) |
|---|---|---|
| Shared memory atomic | ~10 cycles | ~50 cycles |
| Global memory atomic (L2 hit) | ~30 cycles | ~200+ cycles |
| Global memory atomic (L2 miss) | ~400+ cycles | many μs |

Shared memory atomics are **3–10× faster** than global memory atomics in the common case.

**Why shared memory atomics are faster:**

1. **No coherence cross-SM.** Shared memory is private to one SM. Atomic doesn't need to coordinate with other SMs.

2. **No L2 round trip.** The atomic operation happens directly in the SM's shared memory bank.

3. **Lower contention.** Only threads of the same block contend; cross-block contention doesn't exist.

**Use case — privatised histogram:**

A classic technique: each block accumulates a local histogram in shared memory, then one thread per block adds the local result to a global histogram.

```cuda
__global__ void histogram(int *input, int *hist, int n) {
    __shared__ int local_hist[256];
    
    // Initialise local histogram
    if (threadIdx.x < 256) local_hist[threadIdx.x] = 0;
    __syncthreads();
    
    // Each thread atomically updates the local histogram
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        atomicAdd(&local_hist[input[tid] & 0xff], 1);
    }
    __syncthreads();
    
    // One atomic per bin per block to the global histogram
    if (threadIdx.x < 256) {
        atomicAdd(&hist[threadIdx.x], local_hist[threadIdx.x]);
    }
}
```

The hot path (per-element atomic) is on shared memory — fast. The global atomic happens at most 256 times per block — much less than the input size.

**Performance gain:**

For a histogram of 10^9 elements with 256 bins, naive global atomics would be 10^9 contended operations. The privatised version with 1024 threads per block is 10^9 fast shared atomics + 256 × (10^9 / 1024) ≈ 2.5 × 10^5 global atomics. The latter is reduced by **4000×**.

**Result:** Privatised histogram on A100 runs at ~1500 GB/s effective bandwidth — limited by the input read, not the histogram update. The naive version runs at ~10 GB/s — limited by atomic contention.

**Interview insight:** A candidate who reaches for "atomicAdd to shared memory + final reduction" when discussing histograms or accumulators shows they know the canonical CUDA optimisation pattern. This is also called "privatisation" and is one of the most reliably effective CUDA optimisations.
