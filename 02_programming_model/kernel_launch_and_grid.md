# Kernel Launch and Grid Configuration — Interview Questions

**Subject:** CUDA Programming Model
**Topic:** Threads, Blocks, Grids, Launch Configuration, Divergence
**Difficulty tiers:** Fundamentals / Intermediate / Advanced

---

## Fundamentals

### Q1. Explain the CUDA thread hierarchy: thread, block, grid.

**Answer:**

CUDA organises parallel work into three levels:

1. **Thread:** The smallest unit. Each thread runs the kernel function with its own thread index.

2. **Block (CTA — Cooperative Thread Array):** A group of threads (1 to 1024) that share `__shared__` memory and can synchronise via `__syncthreads()`. All threads in a block run on the same SM for the block's lifetime.

3. **Grid:** The complete launch — a collection of blocks that all run the same kernel. Blocks within a grid are independent and can run in any order (or concurrently) across SMs.

**Indexing:**

Inside the kernel, each thread has built-in variables that identify it:
- `threadIdx.{x,y,z}`: position within the block.
- `blockIdx.{x,y,z}`: position within the grid.
- `blockDim.{x,y,z}`: dimensions of each block.
- `gridDim.{x,y,z}`: dimensions of the grid.

A common pattern for processing a 1D array:
```cuda
__global__ void kernel(float *data, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        data[tid] = process(data[tid]);
    }
}
```

The `if (tid < n)` guard handles the case where the launch has more threads than elements (the last block may have inactive threads).

**Launch syntax:**

```cuda
int n = 1000000;
int block_size = 256;
int grid_size = (n + block_size - 1) / block_size;  // ceil division
kernel<<<grid_size, block_size>>>(data, n);
```

**Multidimensional grids:**

For 2D problems (images, matrices), use 2D grids:
```cuda
dim3 block(16, 16);
dim3 grid((width + 15) / 16, (height + 15) / 16);
kernel<<<grid, block>>>(image, width, height);
```

Inside the kernel:
```cuda
int x = blockIdx.x * blockDim.x + threadIdx.x;
int y = blockIdx.y * blockDim.y + threadIdx.y;
```

### Q2. How do you choose a block size?

**Answer:**

Block size affects occupancy, register pressure, and shared memory usage. The right choice depends on the kernel.

**Rules of thumb:**

1. **Always a multiple of 32.** Otherwise the last warp has inactive threads, wasting resources.

2. **Common sizes:** 128, 256, 512. These give good occupancy on most kernels.

3. **Minimum:** 64 threads (2 warps). Smaller is rarely useful — too few warps to hide latency.

4. **Maximum:** 1024 threads (32 warps). Hardware limit on most GPUs.

**Considerations:**

- **Occupancy.** Larger blocks may exceed the SM's resource limits (registers, shared memory), reducing how many blocks can be resident. Smaller blocks may not fully use the SM.

- **Register usage.** A kernel using 64 registers per thread limits a 256-thread block to 16384 registers — fits in a 64K register file with room for several blocks. A 1024-thread block needs 65536 registers — the entire file, so only one block can be resident, hurting latency hiding.

- **Shared memory.** A block using 48 KB of shared memory leaves at most 4 blocks per SM (on a 192 KB SM). Match block size so that the per-block shared memory × number of blocks fits.

- **Synchronisation cost.** Larger blocks mean larger `__syncthreads()` waits — a barrier is faster with fewer threads.

**The CUDA Occupancy Calculator** (Excel sheet historically, now also `cudaOccupancyMaxPotentialBlockSize`) takes register/shared memory usage and gives the optimal block size for max occupancy.

**Empirical approach:**

```cuda
int block_size, min_grid_size;
cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &block_size, my_kernel, 0, 0);
// block_size is the recommended size
int grid_size = (n + block_size - 1) / block_size;
my_kernel<<<grid_size, block_size>>>(args);
```

This API analyses the kernel and returns the block size that maximises occupancy.

**Interview insight:** A candidate who blindly uses 256 or 1024 without understanding the trade-offs is missing nuance. The right answer is "it depends — and here's how I'd measure or compute it".

### Q3. What does `__syncthreads()` do, and what are its constraints?

**Answer:**

`__syncthreads()` is a **barrier** for all threads in a block. Each thread that calls it waits until every other thread in the same block has also called it. After the barrier, all threads can safely see each other's writes to shared memory and global memory.

**Typical use:**

```cuda
__shared__ float data[256];

__global__ void kernel(float *input) {
    int tid = threadIdx.x;
    data[tid] = input[blockIdx.x * blockDim.x + tid];
    __syncthreads();  // wait for all loads to complete
    
    // Now all threads can read each other's contributions
    float sum = 0;
    for (int i = 0; i < 256; i++) sum += data[i];
}
```

Without the barrier, a thread might read `data[i]` before thread `i` has written it. The barrier guarantees all writes are visible to all readers.

**Constraints:**

1. **Block-only.** It synchronises threads within a block, not across blocks. There is no built-in inter-block barrier in a single kernel launch (cooperative groups provide one — see below).

2. **All threads must participate.** If some threads in the block don't reach the barrier (because they're in a divergent branch that doesn't include the `__syncthreads()`), the result is undefined — typically a hang.

```cuda
// BAD — divergent barrier
if (threadIdx.x < 16) {
    __syncthreads();  // some threads never reach this
}
```

This is a deadlock on pre-Volta hardware. On Volta+ (with independent thread scheduling), it's still incorrect but may not deadlock — instead, it's a guaranteed bug in the program logic.

3. **Memory ordering.** `__syncthreads()` is also a memory barrier. After the sync, all writes by all threads are visible.

**Variants:**

- **`__syncthreads_count(predicate)`**: barrier + return the count of threads where `predicate` was non-zero.
- **`__syncthreads_and(predicate)`**, **`__syncthreads_or(predicate)`**: barrier + reduction.
- **`__threadfence()`**: only the memory ordering, not the barrier. Useful for asynchronous patterns.
- **`cooperative_groups::sync(group)`**: more flexible, can sync sub-groups of a block or across the whole grid.

**Performance:**

`__syncthreads()` is fast — typically a single PTX instruction that the warps wait on. Cost is low if all warps are at similar progress; it's effectively the time for the slowest warp to catch up.

**Interview insight:** Knowing the divergent-barrier pitfall and naming `__syncthreads_count` shows real CUDA experience. Most candidates know `__syncthreads` exists; few know how it can deadlock.

---

## Intermediate

### Q4. What is "warp divergence" and how do you minimise it?

(Already covered in detail in `01_gpu_architecture/sm_and_warps.md` Q6. Brief summary here.)

**Answer:**

Warp divergence occurs when threads in the same warp take different branches of a conditional. Both paths execute serially within the warp. Performance cost: the warp's effective throughput drops by the number of distinct paths (2-way divergence = 2× slower, etc.).

**Minimisation strategies:**

1. **Branch on warp boundaries.** Ensure all 32 threads in a warp take the same path. Branch on `(tid / 32)` rather than `tid`.

2. **Branch on block boundaries.** Same idea at block scale — all warps in a block take the same path.

3. **Sort threads by branch type.** Pre-process so threads in a warp have similar work to do.

4. **Use predication for short branches.** The compiler converts simple `if` statements into predicated execution, which has no divergence cost (but does the work for both paths and discards one).

5. **Restructure data so the natural access pattern aligns.** Often the divergent code is a symptom of bad data layout.

### Q5. What is the difference between `<<<grid, block>>>` and `<<<grid, block, shmem, stream>>>`?

**Answer:**

The full kernel launch syntax is:
```cuda
kernel<<<grid_size, block_size, shared_mem_bytes, stream>>>(args);
```

- **`grid_size`**: how many blocks. Can be `int` (1D) or `dim3` (2D/3D).
- **`block_size`**: threads per block. Same.
- **`shared_mem_bytes`**: size of *dynamic* shared memory. Optional, defaults to 0.
- **`stream`**: which CUDA stream to launch on. Optional, defaults to the default stream (0).

**Dynamic shared memory:**

Most kernels declare static shared memory:
```cuda
__shared__ float buf[256];  // static, size known at compile time
```

But sometimes you want a runtime-determined size. Use the `extern __shared__` declaration:
```cuda
__global__ void kernel() {
    extern __shared__ float buf[];  // size given at launch time
    // ...
}

// At launch:
size_t shared_bytes = compute_size_at_runtime();
kernel<<<grid, block, shared_bytes>>>();
```

Inside the kernel, `buf` is a pointer to an array of `shared_bytes / sizeof(float)` floats.

**Multiple dynamic regions:**

You can have only one `extern __shared__` array per kernel. To partition it into multiple regions:
```cuda
extern __shared__ char shmem[];
float *a = (float*)shmem;
int *b = (int*)(shmem + n_a * sizeof(float));
```

Manual offset management.

**Streams:**

Streams enable concurrent kernel execution and overlap with memory copies. Default stream (0) serialises all operations on it.

```cuda
cudaStream_t s1, s2;
cudaStreamCreate(&s1);
cudaStreamCreate(&s2);

kernel_a<<<g, b, 0, s1>>>(args);  // runs on s1
kernel_b<<<g, b, 0, s2>>>(args);  // runs on s2 — possibly concurrent with kernel_a
```

Operations on different streams are independent and may overlap; operations on the same stream are sequential.

**Common usage:**

- Static shared memory: most kernels, cleanest syntax.
- Dynamic shared memory: when the size varies per launch (e.g., per-block tile size adjusted for the input).
- Multiple streams: for multi-tensor pipelines, multi-GPU work, or overlapping kernel + memcpy.

### Q6. What is `cudaDeviceSynchronize()`, and when must you call it?

**Answer:**

`cudaDeviceSynchronize()` blocks the calling host thread until all previously-issued CUDA work on the current device has completed.

**When you need it:**

1. **Before checking results.** A kernel launch is asynchronous — it returns to the host immediately. To use the kernel's output, you must wait for it. `cudaMemcpy(host, device, ..., cudaMemcpyDeviceToHost)` blocks implicitly, so often the sync is hidden.

2. **For accurate timing.** To measure how long a kernel took:
```cuda
auto start = chrono::high_resolution_clock::now();
kernel<<<g, b>>>(args);
cudaDeviceSynchronize();  // wait for kernel to finish
auto end = chrono::high_resolution_clock::now();
```
Without the sync, you measure only the launch time, not the execution time.

3. **For error checking.** Errors in kernels are reported on the next CUDA call. To get them immediately:
```cuda
kernel<<<g, b>>>(args);
cudaDeviceSynchronize();
cudaError_t err = cudaGetLastError();
```

4. **Before mixing CPU and GPU work on the same data.** If the CPU writes to host memory that the GPU is using (via pinned memory or unified memory), sync to ensure consistent state.

**When you don't need it (and shouldn't):**

1. **Between dependent kernels in the same stream.** CUDA streams enforce ordering — kernel B in stream X waits for kernel A in stream X to finish, automatically.

2. **Between kernels and `cudaMemcpyAsync` in the same stream.** Same reason.

3. **For performance-critical code.** Each sync is a host-device round-trip, costing tens of microseconds. Avoid in inner loops.

**Variants:**

- `cudaStreamSynchronize(stream)`: wait for one specific stream, leaving others running.
- `cudaEventSynchronize(event)`: wait for a specific recorded event.
- `cudaDeviceSynchronize()`: wait for everything on the device.

**Common bug:**

Forgetting to sync before timing:
```cuda
auto t1 = now();
kernel<<<g, b>>>(args);  // returns immediately
auto t2 = now();
// (t2 - t1) measures launch overhead, not kernel time
```

Always include the sync (or use CUDA events for more precise GPU-side timing).

**Interview insight:** A candidate who knows when sync is required and when it's redundant shows they understand the asynchronous execution model. Over-syncing is a classic performance bug.

---

## Advanced

### Q7. What is "cooperative groups" in CUDA, and how does it generalise `__syncthreads`?

**Answer:**

**Cooperative groups** (CUDA 9+) is an API for explicit thread groups beyond the rigid block-level synchronisation. It introduces named groups at multiple granularities and allows synchronisation, reductions, and shuffles within those groups.

**Group types:**

1. **`thread_group`**: Generic abstract group.

2. **`thread_block`**: All threads in the current block. Equivalent to traditional `__syncthreads`.

3. **`thread_block_tile<size>`**: A tile of threads within a block (e.g., 16-thread or 32-thread tiles). Useful for sub-warp work.

4. **`coalesced_group`**: All currently-active threads in a warp (the "coalesced" set after divergence).

5. **`grid_group`**: All threads in the current grid. Enables grid-wide synchronisation — but requires cooperative launch.

6. **`multi_grid_group`**: Threads across multiple grids (different kernels). Specialised use.

**Benefits:**

1. **Structured sub-block work.** Instead of awkward `if (threadIdx.x < 16)` patterns, declare a 16-thread tile and operate on it as a unit.

2. **Grid-wide sync.** Pre-cooperative-groups, the only way to synchronise the whole grid was to end the kernel and launch a new one. Cooperative groups + cooperative launch enables `grid.sync()` without ending the kernel.

3. **Composability.** Functions can take a `thread_group` parameter and work with whatever subset is passed in.

**Example — warp-wide reduction:**

```cuda
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__device__ float warp_reduce_sum(float val) {
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(cg::this_thread_block());
    for (int offset = warp.size() / 2; offset > 0; offset /= 2) {
        val += warp.shfl_down(val, offset);
    }
    return val;  // result in lane 0
}
```

This reduces 32 values to one without explicit `__syncthreads` and with no shared memory — just register-to-register shuffles within the warp.

**Grid-wide sync example:**

```cuda
__global__ void cooperative_kernel() {
    cg::grid_group grid = cg::this_grid();
    
    // Phase 1: every thread does some work
    do_work();
    
    grid.sync();  // wait for all threads in the entire grid
    
    // Phase 2: depend on phase 1 results from all blocks
    do_phase_2();
}

// Launch with cooperative launch
void *args[] = {...};
cudaLaunchCooperativeKernel((void*)cooperative_kernel, grid_dim, block_dim, args);
```

**Limits of cooperative launch:**

For `grid.sync()` to work, all blocks must be co-resident on the GPU simultaneously. This caps the grid size to fit on the device, which can be limiting on small GPUs. The benefit is avoiding kernel-launch overhead between phases.

**Use cases:**

- **Iterative algorithms** where each iteration depends on the previous (CG, multigrid, certain graph algorithms).
- **Reductions and scans** that benefit from sub-warp granularity.
- **Generic library code** that should work regardless of how the caller decomposed work.

**Interview insight:** Cooperative groups are mid-2010s CUDA but still relatively unknown. A candidate who uses them shows familiarity with modern CUDA design patterns beyond raw `__syncthreads`.

### Q8. Describe what "stream priorities" do and when to use them.

**Answer:**

CUDA streams can be created with **priorities** (`cudaStreamCreateWithPriority`). When the GPU has more work than it can run simultaneously, higher-priority streams' kernels are scheduled before lower-priority ones.

**Scope:**

- The priority range is hardware-dependent, queryable via `cudaDeviceGetStreamPriorityRange`. Typically -1 (high) to 0 (default) on most consumer GPUs; some support more.
- Priority is relative — there's no absolute "real-time" guarantee.

**How it works:**

1. The GPU's kernel-launch queue picks ready work.
2. When choosing what to launch next, higher-priority streams are checked first.
3. A high-priority kernel that's ready will be launched before a low-priority one that's been waiting longer.

**Important caveat:**

- **Within an SM, kernels do not preempt each other.** Once a low-priority kernel has been launched and is occupying SMs, a high-priority kernel cannot kick it off — it has to wait until the low-priority kernel's blocks finish.
- Priority only affects **launch order**, not currently-running kernels.

**Use cases:**

1. **Interactive vs background work.** A graphics application has a high-priority stream for the rendering kernel and a low-priority stream for asynchronous background computation (e.g., physics, AI). The render kernel always gets scheduled first.

2. **Inference latency on shared GPU.** A real-time inference service handling multiple requests can give priority to latency-critical small requests over batch background ones.

3. **Multi-tenant systems.** A GPU shared between users can use stream priorities (combined with cgroup-like resource limits) to give high-paying users faster scheduling.

**Limitations:**

- Pre-Hopper, no preemption — high-priority work can be blocked by long-running low-priority work that's already executing.
- Hopper introduced **GPC-level partitioning** that lets latency-critical work get its own slice of the GPU without contention.
- Even then, granularity is limited.

**Modern alternative — MIG (Multi-Instance GPU):**

Ampere and later support **MIG**, which physically partitions an A100/H100 into multiple smaller "GPU instances" with isolated SM and memory resources. Each instance behaves like its own GPU. This is a stronger isolation than stream priorities — no scheduling competition because the instances are physically separate.

For multi-tenant scenarios, MIG is often the better answer than stream priorities.

**Interview insight:** Knowing about stream priorities and their preemption caveats — and the modern MIG alternative — shows awareness of the multi-workload sharing problem on GPUs.

### Q9. What is "graph capture" in CUDA, and how does it improve launch overhead?

**Answer:**

**CUDA graphs** (CUDA 10+) are a way to define a sequence of operations (kernel launches, memcpy, events) as a graph object that can be launched repeatedly with one syscall, instead of paying per-operation launch overhead each time.

**Motivation:**

Each individual kernel launch costs ~5–10 μs of host overhead. For workloads with many small kernels — most LLM inference is hundreds of small kernel launches per token — the total launch overhead is significant. A 100-kernel-per-token model at 5 μs each is 500 μs of overhead per token, which can dominate the actual GPU time on a fast model.

**Graph capture flow:**

1. **Begin capture:**
   ```cuda
   cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
   ```

2. **Issue operations as normal:**
   ```cuda
   kernel_a<<<g, b, 0, stream>>>(args);
   kernel_b<<<g, b, 0, stream>>>(args);
   cudaMemcpyAsync(..., stream);
   kernel_c<<<g, b, 0, stream>>>(args);
   ```

3. **End capture and obtain a graph:**
   ```cuda
   cudaGraph_t graph;
   cudaStreamEndCapture(stream, &graph);
   ```

4. **Instantiate (one-time cost):**
   ```cuda
   cudaGraphExec_t exec;
   cudaGraphInstantiate(&exec, graph, NULL, NULL, 0);
   ```

5. **Launch the entire graph repeatedly:**
   ```cuda
   for (int i = 0; i < N; i++) {
       cudaGraphLaunch(exec, stream);
   }
   ```

The launch is now one operation, not N — the graph object encodes the whole sequence.

**Performance benefit:**

- Eliminates per-kernel launch overhead.
- Reduces driver CPU usage.
- The graph can be optimised by the driver (kernel fusion hints, dependency analysis).

For a 100-kernel sequence, graph launch saves ~500 μs per iteration. On a 1-ms-per-iteration workload, that's a 50% improvement.

**Best for:**

- **Inference loops.** Repeated identical sequences of kernels per request.
- **Tight iteration kernels.** Solvers that loop many times.
- **Pipelines with many small ops.** Activation function chains, attention computations.

**Limits:**

- Captured graphs are immutable. To change anything (kernel arguments, sizes), you must capture a new graph or use parameter updates (which have limitations).
- Capture has its own overhead, so the savings only kick in after enough launches.
- Some operations don't capture cleanly (host callbacks, certain libraries that internally use synchronisation).

**LLM inference use:**

Modern inference frameworks (vLLM, TensorRT-LLM, custom serving stacks) capture per-token decode loops as graphs. The decode loop is identical for each token — the same kernels with different KV-cache pointers. Launching the graph instead of issuing 100+ individual kernels per token gives a measurable throughput improvement on small batch sizes where launch overhead matters.

**Interview insight:** CUDA graphs are essential for modern inference performance. Knowing them signals you're up to date with deployment-side CUDA, not just kernel writing.

### Q10. How do CUDA exceptions (segfaults, illegal memory access) propagate, and how do you debug them?

**Answer:**

CUDA errors are mostly **deferred**: they're reported on the next CUDA API call, not at the point they occur. This makes debugging surprisingly hard.

**The flow:**

1. A kernel performs an illegal memory access (out-of-bounds, NULL deref, misaligned, etc.).
2. The thread that caused the error is silently terminated by the GPU's MMU.
3. Other threads in the same kernel may continue running until they too hit an error or finish.
4. The kernel "completes" (in the sense that the launch is no longer outstanding).
5. The next call to a CUDA API — `cudaMemcpy`, `cudaDeviceSynchronize`, even `cudaGetLastError` — returns an error code like `cudaErrorIllegalAddress`.
6. From this point, the device is in an unrecoverable error state. Subsequent CUDA calls also fail. Only `cudaDeviceReset()` clears it.

**The frustration:**

The error is reported "somewhere later", not at the offending line. If you launch 5 kernels and the second causes an error, you see the error at the 5th call. Without further debugging, you don't know which kernel was responsible.

**Debugging techniques:**

1. **Sync after every kernel (in debug builds).** `cudaDeviceSynchronize()` after each launch isolates the error to the specific kernel. Wrap with macros that compile out in release:
```cuda
#define CHECK_KERNEL() do { \
    cudaDeviceSynchronize(); \
    cudaError_t e = cudaGetLastError(); \
    if (e != cudaSuccess) { \
        printf("CUDA error: %s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while(0)

kernel_1<<<...>>>();
CHECK_KERNEL();
kernel_2<<<...>>>();
CHECK_KERNEL();
```

2. **`cuda-memcheck` / `compute-sanitizer`.** NVIDIA's memory error checker. Runs your program and reports illegal accesses with stack traces, even from kernel code. Slow (~10–100× slower) but invaluable.

```bash
compute-sanitizer ./my_program
```

It catches:
- Out-of-bounds reads/writes
- Misaligned accesses
- Use of uninitialised memory
- Race conditions on shared memory
- Use of memory after `cudaFree`

3. **`cuda-gdb`.** A GDB extension for debugging CUDA kernels. Set breakpoints in kernel code, step through threads, inspect register and shared memory state. Slow but very powerful.

4. **`printf` from kernels.** CUDA supports `printf` from device code. The output is buffered and flushed on `cudaDeviceSynchronize`. Easy to use but can produce overwhelming output if all 1024 threads print.

5. **Nsight Compute and Nsight Systems.** Profiling tools that also report errors and warnings.

**Common error types:**

- **`cudaErrorIllegalAddress`**: out-of-bounds or null pointer access from a kernel.
- **`cudaErrorMisalignedAddress`**: unaligned memory access (e.g., reading a `float4` from an unaligned pointer).
- **`cudaErrorLaunchFailure`**: generic kernel failure, including stack overflow.
- **`cudaErrorInvalidConfiguration`**: launch parameters illegal (e.g., too many threads per block).
- **`cudaErrorOutOfMemory`**: allocation failed.

**Stack overflow in kernels:**

Each thread has a small stack (default 1 KB). Recursive functions or large local arrays can overflow it, manifesting as `cudaErrorIllegalAddress` or hard hangs. Increase stack size with `cudaDeviceSetLimit(cudaLimitStackSize, bytes)`.

**Interview insight:** A candidate who can describe the deferred-error model and name `compute-sanitizer` shows they've debugged CUDA in anger. Generic answers like "use a debugger" don't show production experience.
