# CUDA Synchronisation — Interview Questions

**Subject:** CUDA Programming Model
**Topic:** __syncthreads, atomics, cooperative groups, grid sync
**Difficulty tiers:** Fundamentals / Intermediate / Advanced

---

## Fundamentals

### Q1. What kinds of synchronisation does CUDA provide between threads?

**Answer:**

CUDA provides several synchronisation mechanisms at different scopes:

1. **Within a warp (32 threads):**
   - **Implicit lockstep** (pre-Volta) or via `__syncwarp(mask)` (post-Volta).
   - Warp-level intrinsics like `__shfl_sync`, `__ballot_sync`, `__any_sync`, `__all_sync`.
   - Very fast — single-cycle for most.

2. **Within a block (up to 1024 threads):**
   - **`__syncthreads()`** — barrier across all threads in the block.
   - Variants: `__syncthreads_count`, `__syncthreads_and`, `__syncthreads_or`.
   - Cost: tens of cycles.

3. **Across the grid (all threads in the kernel):**
   - **No built-in synchronisation** in the traditional kernel model.
   - **Cooperative groups** offer `grid.sync()` for cooperatively-launched kernels.
   - Otherwise, the only "grid sync" is to end the kernel and launch a new one.

4. **Across kernels (sequential dependencies):**
   - **Streams** enforce ordering — kernel B in stream X waits for kernel A in stream X.
   - **Events** for finer-grained dependencies between streams.

5. **Atomic operations:**
   - `atomicAdd`, `atomicCAS`, `atomicMin`, `atomicMax`, etc.
   - Work on global memory or shared memory.
   - Not really "synchronisation" but enable lock-free coordination between threads.

6. **Memory fences:**
   - `__threadfence()`, `__threadfence_block()`, `__threadfence_system()`.
   - Order memory operations without serialising threads.

**Why no grid-wide barrier by default:**

The classic kernel model assumes blocks are independent and run in arbitrary order. The hardware can run them in any order, even one at a time on a small GPU. A grid-wide barrier would require all blocks to be co-resident on the GPU simultaneously, which the hardware doesn't always allow.

Cooperative launch (`cudaLaunchCooperativeKernel`) provides this guarantee at the cost of restricting grid size.

### Q2. What is an atomic operation, and how is it different from a regular memory write?

**Answer:**

An **atomic operation** performs read-modify-write on a memory location as an indivisible unit. No other thread can observe an intermediate state — the entire operation appears to happen instantaneously.

**Why it matters:**

A regular increment is three steps: load, add 1, store. If two threads do this simultaneously on the same location, both might load the same old value, both add 1, and both store the same new value — losing one increment.

`atomicAdd` performs the read-modify-write atomically, guaranteeing both increments are reflected.

**CUDA atomic operations:**

- `atomicAdd`, `atomicSub` — addition/subtraction (int, float, double on supported GPUs).
- `atomicMin`, `atomicMax` — bounds.
- `atomicAnd`, `atomicOr`, `atomicXor` — bitwise.
- `atomicExch` — atomic exchange (swap).
- `atomicCAS` — compare-and-swap, the building block for arbitrary atomic operations.
- `atomicInc`, `atomicDec` — increment/decrement with bounds.

**Memory scopes:**

Modern CUDA has scoped atomics:
- `atomicAdd` (default): system-wide atomicity (slowest, broadest).
- `atomicAdd_block`: atomic only with respect to threads in the same block (faster).
- `atomicAdd_system`: across the system including CPU memory (rare).

The choice affects how far the atomic must propagate through the cache hierarchy. Block-scoped atomics are much faster because they only synchronise within one SM's L1 cache.

**Performance:**

- Atomic on shared memory (uncontended): ~10 cycles.
- Atomic on global memory (uncontended, L2 hit): ~30 cycles.
- Atomic on global memory (contended, many threads same address): can collapse to serial — 32 threads incrementing the same counter takes 32× the latency.

**Common use:**

1. **Histograms.** Each thread bins its data and atomically increments the bin's counter.

2. **Reductions.** Final reduction step often atomically adds per-block partial sums to a global accumulator.

3. **Work queues.** Atomic enqueue/dequeue for dynamic load balancing.

4. **Locks (rarely).** Building locks via `atomicCAS`. Almost always avoidable in well-designed CUDA code.

**Performance pitfall — contention:**

10,000 threads atomically incrementing the same counter: each thread effectively serialises through that one cache line. Throughput collapses to ~1 atomic per cache-line round trip.

**Fix — privatisation:**

Each block (or warp) has its own counter. Threads atomically update their local one. At the end, one thread per block atomically adds the local count to the global counter. This reduces contention on the global counter by 100× or more.

### Q3. What is a "race condition" in CUDA, and how do you avoid one?

**Answer:**

A **race condition** is a bug where the result depends on the order of thread execution. Different orderings produce different results, and at least one ordering produces a wrong answer.

**Classic CUDA race example:**

```cuda
__global__ void bad_increment(int *counter, int *data) {
    int tid = threadIdx.x;
    int old = *counter;
    *counter = old + 1;       // race!
    data[tid] = old;
}
```

10 threads run this. Each reads `*counter`, increments, writes back. Without atomics, multiple threads might read the same value and write the same `old + 1`. Final counter could be 1, not 10.

**Race in shared memory:**

```cuda
__shared__ float buf[256];

__global__ void bad_buf(float *out) {
    int tid = threadIdx.x;
    buf[tid] = compute();
    // forgot __syncthreads here
    if (tid == 0) {
        float sum = 0;
        for (int i = 0; i < 256; i++) sum += buf[i];  // race — some buf[i] not yet written
        out[blockIdx.x] = sum;
    }
}
```

Without the barrier, thread 0 may read `buf[i]` before thread `i` has written it. Result is garbage that depends on warp scheduling.

**Avoidance:**

1. **`__syncthreads()`** for block-wide ordering. Use whenever a thread needs to read what another thread wrote.

2. **Atomics** for read-modify-write on shared variables. Use when threads must update a shared counter, accumulator, or location.

3. **Independent data per thread.** The simplest race-free design: each thread writes only to memory locations no other thread touches. `data[tid]` is always race-free. Common pattern.

4. **Reduction patterns.** Don't have all threads write to one location; use a tree reduction in shared memory, then one thread writes the final result.

5. **Memory fences.** When you need ordering across blocks (rare in single-kernel code), use `__threadfence()`. But block-to-block synchronisation is hard — usually better to end the kernel and launch a new one.

**Detection — `compute-sanitizer --tool racecheck`:**

NVIDIA's race checker examines the actual access patterns of a running kernel and reports any pair of accesses to shared memory that could be a race (one write, one access, no intervening sync). Slow but reliable.

**Interview insight:** Identifying CUDA races by inspection is a key skill. A candidate who instinctively reaches for `__syncthreads` after writing shared memory and `atomicAdd` for shared counters is well-trained. Vague answers about "synchronise things" suggest unfamiliarity.

---

## Intermediate

### Q4. Describe the warp-level shuffle instructions and their use cases.

**Answer:**

**Warp shuffles** (`__shfl_sync` and friends, post-Kepler) let threads in a warp directly read each other's registers — without going through shared memory.

**Operations:**

- **`__shfl_sync(mask, val, src_lane)`**: Each thread reads `val` from the thread at `src_lane`. Like a permutation.
- **`__shfl_up_sync(mask, val, delta)`**: Each thread reads `val` from `(my_lane - delta)`. Used for prefix sums.
- **`__shfl_down_sync(mask, val, delta)`**: Read from `(my_lane + delta)`. Used for reductions.
- **`__shfl_xor_sync(mask, val, lane_mask)`**: Read from `(my_lane XOR lane_mask)`. Used for butterfly patterns.

The `mask` parameter specifies which threads participate (post-Volta independent thread scheduling requirement).

**Why shuffle is faster than shared memory:**

| Property | Shared memory | Shuffle |
|---|---|---|
| Latency | ~30 cycles | ~2 cycles |
| Bandwidth | 32 values per cycle (no conflicts) | 32 values per instruction |
| Synchronisation | Needs `__syncthreads` | Implicit (warp is already synchronised) |
| Storage | Uses SMEM | Uses registers (no SMEM) |

For warp-internal communication, shuffle is **strictly better** than shared memory — faster, less synchronisation, no storage cost.

**Example — warp-wide sum reduction:**

```cuda
__device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;  // result is in lane 0
}
```

This reduces 32 values to one in 5 instructions, no shared memory, no `__syncthreads`. Much faster than a shared-memory reduction.

**Example — broadcast:**

```cuda
__device__ float broadcast(float val, int src) {
    return __shfl_sync(0xffffffff, val, src);
}
```

Every thread reads the value from thread `src` in one instruction. Useful when one thread computes something and the rest need it.

**Common patterns:**

1. **Reductions (sum, min, max).** Use `shfl_down` halving the offset.
2. **Prefix sums (scans).** Use `shfl_up` with increasing offset.
3. **Broadcasts.** Use `shfl` with constant src.
4. **Transpose within warp.** Use `shfl` with computed lane indices.
5. **Compaction.** Use `__ballot_sync` to find active threads, then shuffle to pack them.

**Constraint:** Shuffle only works *within* a warp. For block-wide operations, use a hierarchical scheme: warp-level shuffle, then warp leaders to shared memory, then a final reduction in shared memory.

### Q5. How do `__threadfence()` and its variants differ from `__syncthreads()`?

**Answer:**

These are different mechanisms with overlapping but distinct purposes.

**`__syncthreads()`:**

A **barrier** — all threads in the block wait until every thread reaches the call. Implies ordering: writes by any thread before the barrier are visible to all threads after.

**`__threadfence()`:**

A **memory fence** — orders memory operations without forcing threads to wait for each other. Each thread continues executing immediately, but the fence guarantees that writes before the fence are visible to the rest of the system before any writes after the fence.

The key distinction:

- `__syncthreads`: control-flow barrier + memory ordering. All threads stop and wait.
- `__threadfence`: memory ordering only. No waiting; threads continue at their own pace.

**When to use `__threadfence`:**

When you need to ensure visibility but not synchronisation. Common pattern — producer-consumer between blocks:

```cuda
__device__ int *flag;
__device__ int *data;

__global__ void producer() {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *data = 42;
        __threadfence();   // ensure data write is visible
        *flag = 1;          // signal that data is ready
    }
}

__global__ void consumer() {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        while (*flag == 0) { /* spin */ }
        __threadfence();   // ensure subsequent reads see post-flag state
        int x = *data;
    }
}
```

Without the producer's `__threadfence`, the store to `data` could become visible *after* the store to `flag`. The consumer would see the flag set but read stale data.

**`__threadfence` variants by scope:**

- **`__threadfence_block()`**: only orders memory accesses within the current block. Cheapest.
- **`__threadfence()`**: orders accesses across the device (GPU). Standard.
- **`__threadfence_system()`**: orders accesses across the entire system, including CPU memory and other GPUs. Most expensive.

The choice depends on who needs to see the ordered writes. For inter-block work on the same GPU, `__threadfence()`. For host-visible writes, `__threadfence_system()`.

**Cost:**

Fences are reasonably cheap (~10–30 cycles) compared to barriers, but more expensive than nothing. Use only when necessary.

### Q6. What is `__ballot_sync` and what is it useful for?

**Answer:**

`__ballot_sync(mask, predicate)` returns a 32-bit value where bit *i* is set if and only if the *i*-th lane (thread) in the warp evaluated `predicate` to true. The result is the same in every thread that participates.

**Example:**

```cuda
__global__ void k() {
    int tid = threadIdx.x;
    bool is_even = (tid % 2 == 0);
    unsigned mask = __ballot_sync(0xffffffff, is_even);
    // mask = 0x55555555 (alternating bits)
}
```

Every thread in the warp sees the same `mask`, encoding which lanes have `is_even == true`.

**Use cases:**

**1. Compaction — finding active threads:**

After a divergent branch, you want only "active" threads to do further work. Use ballot to identify them, then `__popc` (population count) to count them, then shuffle to compact.

**2. Conditional reductions:**

```cuda
unsigned mask = __ballot_sync(0xffffffff, predicate);
int count = __popc(mask);  // number of true predicates
```

This counts how many threads in the warp passed a condition, in two instructions.

**3. Building a "one thread per condition" pattern:**

```cuda
unsigned mask = __ballot_sync(0xffffffff, condition);
int leader = __ffs(mask) - 1;  // first lane with condition true
if (threadIdx.x % 32 == leader) {
    // exactly one thread does this
    do_global_work();
}
```

This picks one thread per warp to do a non-divergent task.

**4. Histogram in shared memory:**

```cuda
unsigned mask = __ballot_sync(0xffffffff, my_bin == target_bin);
int n_in_bin = __popc(mask);
if (lane == 0) {
    atomicAdd(&histogram[target_bin], n_in_bin);
}
```

This counts how many warp threads belong to each bin, then one thread does the atomic — a 32× reduction in atomic contention compared to per-thread atomics.

**Variants:**

- **`__any_sync(mask, predicate)`**: returns non-zero if any thread's predicate is true.
- **`__all_sync(mask, predicate)`**: returns non-zero if all threads' predicates are true.
- **`__match_any_sync(mask, val)`**: returns a mask of threads that have the same value of `val`.
- **`__match_all_sync(mask, val, &result)`**: like above, but only if ALL threads have the same value.

**Why "sync":** post-Volta, these intrinsics require an explicit mask of participating threads. Pre-Volta variants (without `_sync`) assumed implicit warp synchrony and are deprecated.

**Interview insight:** Ballot and shuffle together enable many "warp-cooperative" optimisations. A candidate who can write a histogram or reduction using `__ballot_sync` and `__popc` shows they understand warp-level CUDA, not just block-level.

---

## Advanced

### Q7. How does grid-wide synchronisation via cooperative launch work, and what are its limitations?

**Answer:**

A cooperatively-launched kernel can call `grid.sync()` to wait for all blocks in the grid to reach the same point. Within the kernel:

```cuda
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void cooperative_kernel() {
    cg::grid_group grid = cg::this_grid();

    do_phase_1();
    grid.sync();   // wait for ALL blocks to finish phase 1
    do_phase_2();
}
```

To launch:

```cuda
void *args[] = {...};
cudaLaunchCooperativeKernel((void*)cooperative_kernel, grid_dim, block_dim, args);
```

**Why this is interesting:**

Pre-cooperative-groups, the only way to "synchronise the grid" was to end the kernel and launch a new one. Each kernel boundary cost ~5–10 μs of host-device overhead. For iterative algorithms (CG solvers, graph algorithms with many phases), this overhead dominated.

With grid sync, all phases can run in a single kernel — no host involvement, no per-iteration overhead.

**Hard requirement: all blocks must be co-resident on the GPU.**

For grid sync to make sense, every block must be running concurrently. Otherwise, blocks waiting at the barrier would block blocks that haven't yet been scheduled — deadlock.

The CUDA runtime enforces this by querying the maximum number of blocks that can be co-resident given the kernel's resource usage:

```cuda
int max_blocks_per_sm;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, kernel, block_size, 0);
int max_grid = max_blocks_per_sm * num_sms;
// Launch grid_dim ≤ max_grid
```

**Limitations:**

1. **Grid size capped.** On an A100 with 108 SMs and 32 max blocks per SM, the cap is ~3456 blocks. For some workloads this is plenty; for others it's too small.

2. **Lower max occupancy.** Forcing many blocks to co-reside means each gets fewer per-SM resources, hurting occupancy.

3. **Limited GPU support.** Cooperative launch requires CC 6.0+ and is not supported on all multi-GPU configurations.

4. **One launch per device.** The grid is on one GPU; multi-grid sync (across GPUs) requires `cudaLaunchCooperativeKernelMultiDevice` and even tighter constraints.

**Use cases:**

1. **Conjugate gradient solvers.** Multiple iterations of "sparse matrix-vector multiply, dot product, update vectors". Each step needs grid sync. Eliminating per-iteration kernel-launch overhead can give 2–5× speedup.

2. **Graph BFS/SSSP.** Each level expands a frontier; the next level depends on the current. Grid sync between levels.

3. **Iterative refinement** in HPC.

**Modern alternative — CUDA graphs:**

For static iteration counts, CUDA graphs (Q9 of `kernel_launch_and_grid.md`) can capture multiple kernel launches and replay them with one launch. Often gives the same speedup as cooperative launch with fewer constraints.

**Interview insight:** A candidate who knows both cooperative launch and CUDA graphs and can explain when each is preferred shows real CUDA optimisation experience. Cooperative launch is the older mechanism; graphs are usually preferred for new code.

### Q8. Why is `volatile` important in CUDA, and where does it get used?

**Answer:**

In CUDA, `volatile` has the same meaning as in C/C++: tell the compiler not to cache the value in a register. Every read goes to memory, every write goes to memory immediately.

**Why it matters in CUDA:**

When threads communicate through shared or global memory, the compiler may optimise away "redundant" reads or delay writes. This is correct for single-threaded code but breaks multi-threaded patterns.

**Classic example — busy-wait spin:**

```cuda
__shared__ int flag;
__device__ void wait_for_flag() {
    while (flag == 0) { /* spin */ }
}
```

Without `volatile`, the compiler can hoist `flag == 0` out of the loop — it sees no other modification within the function and concludes the value never changes. The result is an infinite loop.

With `volatile`:

```cuda
__shared__ volatile int flag;
while (flag == 0) { }
```

The compiler now reads `flag` from memory on every iteration. The spin works.

**Where it's used:**

1. **Producer-consumer flags.** As above, flags signaling work between blocks or within shared memory.

2. **Lock-free patterns.** Spinlocks, queue head/tail pointers, lock variables.

3. **Memory-mapped registers** (rare in CUDA but possible).

**Modern alternative — atomics:**

Most uses of `volatile` for synchronisation are now better expressed with atomics or memory fences. Atomics are more explicit about intent and don't rely on compiler-specific behaviour for `volatile`.

```cuda
__shared__ int flag;
while (atomicAdd(&flag, 0) == 0) { }   // explicit atomic load via add-zero
```

Or, since CUDA 9, you can use `cuda::atomic` from the `<cuda/atomic>` header for proper C++11-style atomics with explicit memory orders.

**`volatile` and warp shuffles:**

Pre-Volta, `volatile` shared memory was sometimes used to "force" the compiler to materialise a value visible to all warp threads. Post-Volta, with independent thread scheduling, this no longer works reliably; use `__shfl_sync` instead.

**Interview insight:** `volatile` in CUDA is a low-level hack that worked in older code. Modern code should use atomics or memory fences. A candidate who reaches for `volatile` first should be asked why not atomics — and the right answer is "because I'm reading legacy code, not writing new code".

### Q9. What is the cost of `atomicAdd` on global memory under heavy contention, and how do you reduce it?

**Answer:**

Under uncontended access, `atomicAdd` on global memory takes ~30 cycles (an L2 hit + minor extra latency for the atomic). Under contention, the cost grows in proportion to the number of contending threads — potentially hundreds of microseconds for a single operation if thousands of threads target the same address.

**Why contention is so expensive:**

1. **Cache line ownership.** The atomic must hold the cache line in modified state. Each contending thread has to acquire ownership, which means invalidating it from every other cache that has it.

2. **Serialisation.** L2 processes atomics for the same cache line one at a time. 32 threads of one warp competing for the same line take ~32× the latency.

3. **Cross-SM contention.** Multiple SMs hitting the same line cause coherence traffic across the on-chip interconnect.

**Numerical example:**

10,000 threads incrementing a single counter. The counter sits on one cache line. Each increment must hold the line — they go through serially. With ~30 cycles per atomic, 10,000 increments takes ~300,000 cycles ≈ 200 μs. The kernel is starved on this single contention point.

**Mitigation strategies:**

**1. Privatisation (the most important):**

Each block has its own counter in shared memory or its own slot in a per-block global array. Threads atomically update the local one. At the end, one thread per block atomically adds the local count to the final global counter.

```cuda
__global__ void histogram_privatized(int *input, int *hist, int n) {
    __shared__ int local_hist[256];
    if (threadIdx.x < 256) local_hist[threadIdx.x] = 0;
    __syncthreads();

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        atomicAdd(&local_hist[input[tid] & 0xff], 1);  // local atomics
    }
    __syncthreads();

    if (threadIdx.x < 256) {
        atomicAdd(&hist[threadIdx.x], local_hist[threadIdx.x]);  // global, but only 256 per block
    }
}
```

The contention is now per-block (within a single SM), and the global update is at most one atomic per bin per block — orders of magnitude fewer.

**2. Warp-level aggregation:**

Use `__ballot_sync` and `__popc` to count contributions within a warp, then have one thread per warp do the global atomic.

```cuda
unsigned mask = __ballot_sync(0xffffffff, my_bin == TARGET_BIN);
int count = __popc(mask);
if (lane == 0) {
    atomicAdd(&counter, count);
}
```

This reduces atomic count by 32×.

**3. Sharded counters:**

Replace the single counter with an array of N counters. Each thread picks one based on `tid % N`. At the end, sum them up. Trades extra summation work for reduced contention.

**4. Use `atomicAdd_block` if applicable:**

Block-scoped atomics are cheaper because they only need synchronisation within the SM's L1 cache, not across the device. Only works if all participating threads are in the same block.

**5. Batch updates:**

Each thread accumulates locally for many iterations before flushing to the shared counter. Reduces atomic frequency.

**Profiling:**

Nsight Compute reports atomic throughput and contention metrics. A kernel where atomics are the bottleneck shows up clearly in the GPU stall analysis.

### Q10. What is "memory coalescing" and how does it relate to atomic operations?

**Answer:**

**Memory coalescing** is the hardware optimisation where 32 thread accesses to consecutive 4-byte (or 8-byte) memory addresses are merged into a single 128-byte transaction. This is critical for global memory bandwidth — coalesced access uses 100% of HBM bandwidth, while uncoalesced access can drop to 1/32.

**Atomics and coalescing:**

Atomic operations have a special path through the L2 cache and don't benefit from coalescing the same way regular loads/stores do. Each atomic:

1. Goes to L2.
2. L2 acquires/maintains the cache line.
3. Performs the atomic operation.
4. Returns the result.

When 32 threads in a warp do atomics on **the same cache line** (e.g., all incrementing nearby counters), L2 may or may not be able to serve them in parallel depending on hardware generation. Modern GPUs (Volta+) do try to coalesce same-line atomics, but the throughput is far below regular coalesced access.

When the 32 threads do atomics on **32 different cache lines**, you get one atomic per cache line per cycle, similar to a 32-way uncoalesced read — terrible.

**Implications:**

1. **Histogram on a small bin count fits in one cache line.** A 16-bin histogram of 4-byte counters = 64 bytes, fits in one cache line. Many threads can share-update it relatively efficiently. A 65536-bin histogram is many cache lines and atomics scatter across them.

2. **Atomics into a per-thread output array are cheap.** Each thread targets its own location, no contention.

3. **Per-block privatisation works because each block's local copy lives in one shared-memory bank arrangement** (or a small set of cache lines), keeping atomic contention local.

**Coalescing rules in 2024:**

- **Loads and stores:** consecutive 32 × 4-byte = 128 bytes, naturally aligned. One transaction.
- **64-byte and 32-byte transactions** are also possible for partial warps or smaller types.
- **Cache lines are 128 bytes** on most modern NVIDIA GPUs.
- **Misaligned loads** issue 2 transactions instead of 1, halving bandwidth.
- **Strided loads** issue many transactions per warp, scaling badly.

**Coalesced load pattern:**

```cuda
int tid = blockIdx.x * blockDim.x + threadIdx.x;
float val = data[tid];   // tid 0..31 in warp, addresses are 0..124 — one 128-byte transaction
```

**Uncoalesced (strided):**

```cuda
float val = data[tid * 8];  // addresses are 0, 32, 64, ... — 32 transactions
```

**Profiling:**

Nsight Compute reports the "global memory load efficiency" — the fraction of transferred bytes that the kernel actually used. 100% means perfectly coalesced. Anything below 50% indicates significant inefficiency that should be fixed.

**Interview insight:** Coalescing is the single biggest CUDA performance lever after avoiding the wrong memory space. A candidate who writes well-coalesced code without thinking about it — and knows when atomics are the right tool vs the wrong one — has internalised the GPU memory model.
