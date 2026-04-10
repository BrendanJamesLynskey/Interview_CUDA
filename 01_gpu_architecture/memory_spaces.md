# GPU Memory Spaces — Interview Questions

**Subject:** CUDA / GPU Architecture
**Topic:** Global, Shared, Constant, Texture, Registers
**Difficulty tiers:** Fundamentals / Intermediate / Advanced

---

## Fundamentals

### Q1. Name the CUDA memory spaces and their characteristics.

**Answer:**

| Memory space | Scope | Latency | Bandwidth | Typical use |
|---|---|---|---|---|
| **Registers** | Per-thread | 1 cycle | 10+ TB/s aggregate | Thread-local variables |
| **Shared memory** | Per-block | 20–30 cycles | 15+ TB/s per SM | Block-level cooperation |
| **L1 cache** | Per-SM | 20–30 cycles | Same SRAM as shared memory | Automatic caching |
| **L2 cache** | Device-wide | 200 cycles | 4 TB/s | Shared between SMs |
| **Global memory (HBM)** | Device-wide | 400–800 cycles | 1.5–3 TB/s | Bulk data |
| **Constant memory** | Device-wide (read-only) | Cached: fast; uncached: global-memory speed | Broadcast to warp | Lookup tables, kernel arguments |
| **Texture memory** | Device-wide (read-only) | Cached, 2D-aware | Same as L2 | Image processing, spatial locality |
| **Local memory** | Per-thread (private) | Same as global | Same as global | Register spills, arrays with dynamic indices |

**Key points:**

1. **Registers are fastest but scarce.** Each SM has 256 KB of registers, divided among resident threads. More registers per thread = fewer resident threads = lower occupancy.

2. **Shared memory is user-managed L1.** Declared with `__shared__`, its contents persist only for the lifetime of a block. It's the primary mechanism for inter-thread communication within a block.

3. **Global memory is the big pool.** Most data starts here (copied from the host) and ends here (copied back). It's slow in absolute terms but has massive bandwidth when accessed correctly (coalesced).

4. **Constant and texture are legacy read-only paths.** Modern code often uses regular global memory + L1 cache instead, but they still have niche uses.

5. **Local memory is a misnomer.** It's actually *global* memory, used by the compiler when a thread has too many live variables or uses an array with dynamic indices. Slow.

### Q2. What is shared memory and why is it faster than global memory?

**Answer:**

**Shared memory** is SRAM on-chip, per SM, shared by all threads in a block. It's explicitly declared in CUDA with `__shared__`, either statically:

```cuda
__shared__ float tile[16][16];
```

or dynamically:

```cuda
extern __shared__ float shared_data[];
// kernel<<<grid, block, shared_bytes>>>(...);
```

**Why it's fast:**

1. **On-die SRAM.** Unlike global memory (which is off-die HBM with 400-cycle latency), shared memory is on the same silicon as the SM. Latency is ~20–30 cycles, similar to L1 cache.

2. **No coherence or TLB overhead.** Shared memory is directly accessed by its index — no cache lookup, no address translation, no snooping.

3. **High bandwidth.** Shared memory is banked into 32 parallel banks (matching warp size). A warp with non-conflicting access can read/write one value per bank per cycle — 32 values per cycle, matching warp width.

4. **Explicit management.** The programmer knows exactly what's in shared memory and when. No eviction surprises.

**Typical pattern — tiling:**

```cuda
__global__ void matmul_tiled(float *A, float *B, float *C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0;

    for (int t = 0; t < N / TILE; t++) {
        // Load a TILE×TILE block from global memory into shared.
        As[threadIdx.y][threadIdx.x] = A[row * N + t * TILE + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(t * TILE + threadIdx.y) * N + col];
        __syncthreads();  // wait for all threads to finish loading

        // Use the shared data for TILE independent multiply-accumulates.
        for (int k = 0; k < TILE; k++) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();  // wait before loading next tile
    }

    C[row * N + col] = sum;
}
```

Each shared-memory element is loaded once from global memory, then used TILE times by multiple threads. This **reuse ratio** is the heart of every tiled GPU kernel.

**Cost considerations:**

1. **Shared memory usage limits occupancy.** An SM has ~100–228 KB (depending on generation). If a block uses 48 KB, only 4 blocks fit per SM. Balance shared memory size against how many blocks need to be resident.

2. **Synchronisation overhead.** `__syncthreads()` is a barrier — all threads in the block must reach it. Two barriers per iteration is typical and not free (though cheap compared to global memory traffic saved).

3. **Bank conflicts.** If two threads in the same warp access different addresses in the same bank, the access serialises. See `03_memory_and_performance/shared_memory_and_bank_conflicts.md`.

### Q3. What is constant memory and when is it useful?

**Answer:**

**Constant memory** is a read-only memory space (from the GPU's perspective) declared with `__constant__`:

```cuda
__constant__ float kernel_filter[7][7];

void host_setup() {
    float filter[7][7] = {...};
    cudaMemcpyToSymbol(kernel_filter, filter, sizeof(filter));
}

__global__ void use_filter() {
    float val = kernel_filter[threadIdx.y][threadIdx.x];
    // ...
}
```

**Key properties:**

1. **Cached.** Constant memory has a dedicated cache (`constant cache`), separate from L1 and L2. A hit is ~1-cycle latency.

2. **Broadcast.** When all threads in a warp read the *same* address, the cache does a single broadcast — one read, 32 results. This is the design sweet spot.

3. **Limited size.** 64 KB total, same as the constant cache size.

4. **Host-writable, device-read-only.** Set it up from the host via `cudaMemcpyToSymbol`; the device kernel cannot write to it.

**When to use:**

1. **Lookup tables referenced uniformly by all threads.** Classic example: a convolution kernel's filter coefficients, used identically by all threads.

2. **Kernel launch parameters.** CUDA actually uses the constant cache to deliver kernel arguments — that's where the magic `argc/argv` from the kernel launch live.

3. **Small, read-only, broadcast-pattern data.** Frequent-access constants that would otherwise load from global memory every time.

**When NOT to use:**

1. **Large data.** 64 KB is small. A 1 MB lookup table won't fit.

2. **Thread-specific reads.** If each thread reads a different constant address, the cache serialises the accesses. Each warp becomes 32 serial loads, worse than a regular global memory load (which would coalesce). Use regular global memory in this case.

3. **Write-once-read-many data that doesn't need broadcast.** A regular global memory allocation, possibly in the read-only cache (`__ldg()` hint) may work just as well.

**Modern alternative — `__ldg()`:**

Starting with Kepler, the compiler can use the read-only cache (the old texture cache) for any pointer that's `const __restrict__`. The `__ldg()` intrinsic forces this. Often a cleaner option than constant memory for read-only data that's too big for 64 KB:

```cuda
__global__ void my_kernel(const float * __restrict__ input) {
    float val = __ldg(&input[threadIdx.x]);  // loaded via read-only cache
}
```

**Interview insight:** Constant memory is narrow in its niche — "broadcast a small lookup table". Many candidates know it exists; few know when it's actually the right choice. A candidate who explains the broadcast pattern vs thread-specific reads shows real CUDA optimisation experience.

---

## Intermediate

### Q4. What is the difference between shared memory and L1 cache, and how are they configured?

**Answer:**

On modern NVIDIA GPUs, shared memory and L1 cache physically share the same SRAM pool on each SM. The programmer (or kernel) can configure how much of the pool is used as shared memory vs L1 cache.

**On A100 (Ampere):**

- Total SRAM per SM: 192 KB.
- Shared memory can be configured from 0 to 164 KB per block.
- L1 cache uses the remainder.

**On H100 (Hopper):**

- Total SRAM per SM: 228 KB.
- Shared memory up to 228 KB per block (via the distributed shared memory mechanism).
- L1 caches 32 KB when shared memory is at max.

**Why they share the pool:**

Shared memory and L1 cache are both small, low-latency SRAM. Having one flexible pool lets each kernel choose what it needs:

- A kernel using aggressive tiling (matrix multiply, convolution) wants lots of shared memory.
- A kernel with irregular access patterns (graph traversal, tree walks) wants lots of L1 cache.

**Configuration:**

- **Host-side:** `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)`.
- **Kernel attribute:** `cudaFuncSetCacheConfig` lets you prefer L1 or shared for a kernel.

**Differences in usage semantics:**

| Property | Shared memory | L1 cache |
|---|---|---|
| Programmer-managed | Yes (explicit load/store) | No (automatic) |
| Access pattern | Explicit index by programmer | Follows thread loads |
| Persistence | Per-block lifetime | Per-kernel lifetime (and beyond, if hit) |
| Eviction | None — data stays until block exits | LRU/automatic |
| Banks / conflicts | 32 banks, conflicts possible | Cache lines, no user-visible conflicts |

**Modern direction — less L1 reliance:**

Most high-performance kernels rely on explicit shared memory, not automatic L1. Reasons:

1. **Determinism.** Shared memory behaviour is predictable; L1 behaviour depends on the kernel's access pattern and is harder to tune.

2. **Higher effective bandwidth.** Shared memory can deliver 32 values per cycle; L1 delivers 128 bytes per access (still good but less flexible).

3. **Explicit is simpler to profile.** Nsight Compute metrics for shared memory are direct; for L1 cache they're inferred.

That said, L1 caching of uniform data (loop invariants, constant index lookups) is useful and automatic — no code required.

### Q5. What is "local memory" in CUDA, and when does it get used unexpectedly?

**Answer:**

**Local memory** is a per-thread, private memory space. Despite the name, it's actually stored in **global memory** (HBM) and has the same latency and bandwidth characteristics — slow.

**When the compiler uses local memory:**

1. **Register spills.** If a thread's live variables don't fit in the available registers (determined by `maxregcount` and the SM's register file size), some variables are spilled to local memory. Those variables become global-memory accesses at every use.

2. **Arrays with dynamic indices.** If a thread has `float arr[16]` and indexes it with a runtime variable (`arr[i]` where `i` is not known at compile time), the compiler cannot place the array in registers (registers are not addressable) and puts it in local memory instead.

3. **Very large thread-private data.** Any array too large to fit in registers.

**Why this matters for performance:**

Local memory is just as slow as global memory. A kernel that looks "register-local" but silently spills to local memory can be 10–100× slower than expected.

**Detection:**

- Compile with `--ptxas-options=-v`. The output shows:

   ```
   ptxas info    : Compiling entry function 'my_kernel' for 'sm_80'
   ptxas info    : Function properties for my_kernel
   8 bytes stack frame, 12 bytes spill stores, 12 bytes spill loads
   ```

   Any non-zero "spill stores" or "spill loads" indicates register pressure. The size of spills correlates with performance impact.

- Nsight Compute reports "local memory overhead" as a percentage of total memory traffic.

**How to avoid it:**

1. **Reduce register pressure.** Simplify expressions, split kernels into smaller ones, use `__launch_bounds__` to cap registers per thread.

2. **Use shared memory for local arrays.** If you have a `float arr[16]` per thread with dynamic indexing, consider storing `arr` in shared memory with indexing by `threadIdx.x * 16 + i`. Much faster than local memory.

3. **Unroll loops.** Sometimes a loop with `arr[i]` becomes register-resident if `i` unrolls to a compile-time constant.

4. **Use `__restrict__` and `const` qualifiers.** Lets the compiler do better register allocation.

**Interview anecdote:**

A classic CUDA bug: a programmer writes `float cache[32]; for (int i = 0; i < 32; i++) cache[tid % 32] = data[i];` expecting this to be register-resident. Because of the dynamic `tid % 32` index, it goes to local memory. Kernel runs 50× slower than expected. Debugging requires seeing the ptxas output and recognising "spill stores" as the smoking gun.

### Q6. What is "unified memory" in CUDA, and what are its trade-offs?

**Answer:**

**Unified memory** (since CUDA 6, Kepler+) is a memory allocation scheme where the same pointer is valid on both the CPU and GPU. The runtime handles data migration transparently based on which side touches the memory.

**Usage:**

```cuda
float *data;
cudaMallocManaged(&data, size);  // allocates unified memory

// CPU can write to it:
for (int i = 0; i < N; i++) data[i] = i;

// GPU can read and write to it:
my_kernel<<<grid, block>>>(data);
cudaDeviceSynchronize();

// CPU can read results:
printf("%f\n", data[0]);

cudaFree(data);
```

No explicit `cudaMemcpy` is needed. The runtime migrates pages between CPU and GPU memory as each side accesses them.

**How it works (post-Pascal):**

1. Pages are initially allocated on the CPU's host memory (or GPU memory — configurable).
2. When the GPU kernel runs and touches a page, a GPU page fault fires. The CUDA driver migrates the page from CPU to GPU memory.
3. Subsequent GPU accesses hit local GPU memory at full speed.
4. When the CPU later touches the page, the reverse happens — migration back.

**Advantages:**

1. **Programming simplicity.** No manual `cudaMemcpy` or dual allocations. Write code that looks like regular C and it works across CPU and GPU.

2. **On-demand data movement.** Only pages actually touched are migrated, potentially saving bandwidth if the GPU doesn't access all the data.

3. **Large datasets exceeding GPU memory.** Unified memory can spill to host RAM, supporting working sets larger than GPU memory (at the cost of many page faults).

4. **Prefetching hints.** `cudaMemPrefetchAsync()` tells the runtime to migrate pages before they're needed.

**Disadvantages:**

1. **Page fault latency.** A kernel that touches pages the GPU doesn't have takes a fault per missing page. Faults are slow — hundreds of microseconds to milliseconds.

2. **Thrashing.** If the CPU and GPU both access the same page alternately, it ping-pongs between them. Much slower than explicit copies.

3. **Explicit copies can be faster.** A well-sized `cudaMemcpy` is often faster than waiting for the runtime to page-fault in the same data.

4. **Granularity.** Migration is at page granularity (4 KB), which may be too coarse for sparse access patterns.

**When to use:**

1. **Rapid prototyping.** Get a GPU implementation working quickly without boilerplate data management.

2. **Data structures with complex pointers.** Trees, graphs, and linked data structures with pointers are painful to copy explicitly. Unified memory just works.

3. **Shared CPU + GPU workloads.** A pipeline where CPU and GPU collaborate on the same data.

4. **Oversubscription.** Workloads with datasets larger than GPU memory but that access a small working set at a time.

**When NOT to use:**

1. **Performance-critical kernels.** Explicit copies + `cudaMemcpyAsync` gives deterministic behaviour.

2. **Kernels that touch most of the data.** No migration benefit; just pay the overhead.

3. **Low-latency requirements.** Page-fault-based migration is non-deterministic.

**`cudaHostAlloc` alternative — pinned memory:**

If you want zero-copy CPU/GPU access without migration, allocate pinned host memory and register it with the GPU. GPU accesses go across PCIe — slow per-access but no setup cost. Useful for streaming scenarios.

**Interview insight:** Unified memory is a productivity feature. A candidate who uses it for everything misses the performance nuances; one who dismisses it entirely misses a useful tool. The nuanced answer is "prototype with unified, optimise to explicit when needed".

---

## Advanced

### Q7. What is "texture memory" and why does it still have niche uses despite global memory being the default?

**Answer:**

**Texture memory** is NVIDIA's original mechanism for accessing read-only 2D (and 3D) data with spatial locality. It has:

1. **A dedicated texture cache** separate from L1/L2 (though on modern GPUs they share underlying SRAM).
2. **2D spatial caching.** Adjacent threads accessing adjacent 2D coordinates share cache lines efficiently, even when the access pattern isn't 1D-coalesced.
3. **Hardware filtering.** Linear interpolation between texels, bilinear filtering, etc. — all in hardware, one instruction.
4. **Automatic boundary handling.** Clamping, wrapping, border values — no per-access check needed.
5. **Normalised coordinates.** Access by `(u, v)` in `[0, 1]` instead of integer indices.

**Why it existed:**

Texture memory was designed for graphics workloads where spatial 2D patterns are the norm (image filtering, texture mapping, convolution). It was also useful when global memory coalescing rules were strict and texture cache was the only way to get random-access performance.

**Modern relevance:**

With Kepler and later, the general L1/L2 cache became much better at handling random access, and texture's dedicated role shrank. However, texture memory still has niches:

1. **2D spatial locality that isn't 1D-aligned.** Image processing where threads access (x, y) neighbours — the texture cache's 2D awareness can beat L1's 1D line-based caching.

2. **Hardware filtering.** If you need linear interpolation (resampling images, volume rendering), doing it via `tex2D(tex, u, v)` with `cudaFilterModeLinear` is free. Software interpolation in CUDA costs extra instructions.

3. **Boundary handling.** Reading slightly outside the image bounds with clamp mode is handled in hardware — no branch, no code.

4. **Read-only cache in the fast path.** Binding as a texture ensures the read-only cache is used (equivalent to `__ldg`), which can improve performance for uniform reads across a warp.

**Usage (modern syntax with `cudaTextureObject_t`):**

```cuda
cudaTextureObject_t tex;
// ... bind to array or linear memory ...

__global__ void kernel(cudaTextureObject_t tex) {
    float val = tex2D<float>(tex, x, y);  // 2D read with optional filtering
}
```

**Old syntax (`texture<float, 2>` references) is deprecated** because it's stateful and poorly composable.

**When to use:**

- Image and video processing with interpolation needs.
- Medical imaging (volume rendering).
- Any 2D convolution where the filter has non-integer stride.

**When to stick with global memory:**

- General compute kernels.
- 1D-coalesced access patterns.
- Writable buffers (textures are read-only in the kernel).

**Interview insight:** Candidates who work on GPU image processing or medical imaging are likely to know texture memory well. General HPC and deep learning candidates rarely touch it. The right answer to "should I use texture?" is usually "only if you need hardware interpolation or have strong 2D locality".

### Q8. What is "GPUDirect RDMA" and how does it change the CPU-GPU-NIC data flow?

**Answer:**

**GPUDirect RDMA** allows a third-party device (typically a network card) to read from or write to GPU memory directly via PCIe, bypassing the CPU and main memory. It's a family of NVIDIA features for removing the CPU from the data path.

**Without GPUDirect:**

A packet from the network containing data destined for the GPU travels:
1. NIC → CPU system memory (DMA).
2. CPU interrupt, driver wakes, posts a CUDA memcpy.
3. System memory → GPU memory (DMA via CUDA).

Two DMA transfers, one through system memory, CPU intermediary.

**With GPUDirect RDMA:**

1. NIC → GPU memory directly (DMA over PCIe).

One DMA. No CPU involvement. The CPU is informed of completion via MSI but never touches the data.

**Requirements:**

- An RDMA-capable NIC (Mellanox ConnectX-5 or later, Broadcom).
- A GPU with GPUDirect support (Tesla, Quadro, recent GeForce).
- A compatible PCIe topology — ideally, the NIC and GPU on the same PCIe switch to avoid going through the CPU's PCIe root complex.
- Driver support — NVIDIA's `nvidia-peermem` kernel module.
- Application use of RDMA APIs that support GPU memory buffers.

**Performance benefits:**

1. **Reduced latency.** One PCIe transfer instead of two.

2. **Higher bandwidth.** Bypassing system memory avoids contention on the CPU's memory bandwidth.

3. **CPU offload.** The CPU is free to do other work instead of marshalling data between NIC and GPU.

**Real-world use:**

1. **Distributed training (Horovod, NCCL).** Multi-GPU multi-node training shares gradients between GPUs over InfiniBand. NCCL uses GPUDirect RDMA to move gradient tensors directly between remote GPUs.

2. **HPC clusters.** Simulation codes that exchange boundary data between GPUs on different nodes.

3. **Inference at scale.** Front-end routers placing requests directly onto GPU memory for batching.

**GPUDirect Storage:**

A related feature: DMA directly between an NVMe SSD and GPU memory. Used for loading large datasets (machine learning training) without staging through system memory.

**GPUDirect P2P:**

Two GPUs on the same PCIe tree can copy directly between each other's memory without going through system memory. Required for multi-GPU communication within a single node.

**Interview insight:** GPUDirect is specialty knowledge that signals experience with distributed training or HPC. A candidate who mentions it when discussing multi-GPU scaling shows they've thought about the full data path, not just the compute kernel.

### Q9. What is "zero-copy" host memory in CUDA, and when is it preferable to explicit copies?

**Answer:**

**Zero-copy host memory** is pinned (page-locked) host memory that is mapped into the GPU's address space. GPU kernels can read and write it directly via PCIe without any explicit `cudaMemcpy`.

**Allocation:**

```cuda
float *host_ptr;
cudaHostAlloc(&host_ptr, bytes, cudaHostAllocMapped | cudaHostAllocPortable);

float *device_ptr;
cudaHostGetDevicePointer(&device_ptr, host_ptr, 0);

// Kernel can use device_ptr to access host memory directly.
my_kernel<<<grid, block>>>(device_ptr);
```

Or on systems with unified virtual addressing (UVA, all modern CUDA), just `cudaHostAlloc` with `cudaHostAllocMapped` and the host pointer is valid on both sides.

**Why "pinned":**

Regular `malloc`'d host memory is pageable — the OS can swap it out. GPUs cannot DMA to pageable memory because the physical address can change. Pinning the memory (via `mlock()` internally) prevents this, giving the GPU a stable physical address to DMA against.

**How zero-copy works:**

When a GPU thread reads or writes zero-copy memory:
1. The GPU's memory controller detects the virtual address is in host memory.
2. Issues a PCIe transaction to read/write the bytes.
3. The transaction traverses PCIe to the CPU's memory controller.
4. Data is returned (for reads) or the write is committed.

Per access, this is **slow**: PCIe round-trip is microseconds (vs tens of nanoseconds for local GPU memory). But no explicit copy setup is needed.

**When zero-copy helps:**

1. **Small, rarely-accessed data.** Kernel arguments, configuration structures, debug counters. Not worth a separate copy.

2. **Streaming workloads where data is consumed once.** Reading input data sequentially across PCIe is nearly as fast as explicit copy (the same PCIe bandwidth is used either way), and saves the round-trip of "copy, then consume".

3. **Prototyping.** Simple, no memcpy bookkeeping.

4. **Result writeback with only a few outputs.** Writing final results directly to host memory, avoiding a device→host copy.

**When zero-copy hurts:**

1. **Data reused many times.** Every access crosses PCIe. An explicit copy to GPU memory pays once; zero-copy pays every read.

2. **Bandwidth-intensive kernels.** PCIe is slower than GPU HBM. A compute kernel loading 1 GB per second via zero-copy bottlenecks on PCIe (~25 GB/s) instead of HBM (~1500 GB/s).

3. **Cache pollution.** GPU loads of host memory pollute the caches with data the kernel might only use once.

**Comparison with unified memory:**

- **Zero-copy:** Pointer is physically on the host side. Every GPU access crosses PCIe. No migration. Simple, predictable, slow.
- **Unified memory:** Pointer starts on the host, but the runtime migrates pages to GPU memory on first touch. Fast after migration, slow on first touch (page fault).

Use zero-copy for tiny shared data that's touched once or twice; use unified memory for larger allocations where the migration amortises.

### Q10. What is the role of L2 cache in modern NVIDIA GPUs, and how can you use "persisting L2" to optimise reuse?

**Answer:**

The **L2 cache** is a device-wide cache on NVIDIA GPUs, sitting between the SMs and HBM. All SMs share it. Size has grown dramatically — H100 has 50 MB L2, up from A100's 40 MB and V100's 6 MB.

**What L2 does:**

1. **Caches global memory reads.** A warp's load hits L2 on the second access (if the data is still cached) instead of going all the way to HBM.

2. **Handles atomic operations.** Global atomics that target cached lines are serviced in L2 without going to HBM.

3. **Compression.** L2 transparently compresses certain patterns (zeros, repetitions) for effective bandwidth gains.

4. **Cross-SM sharing.** Multiple SMs reading the same global address hit the shared L2 instead of each going to HBM.

**L2 vs HBM bandwidth:**

- HBM (A100): ~1550 GB/s aggregate.
- L2 (A100): ~4 TB/s aggregate.

L2 is ~2.5× faster than HBM. A kernel whose working set fits in L2 runs at L2 bandwidth, not HBM bandwidth. This is a ~2.5× performance improvement with no code changes — but only if the data actually fits.

**L2 persistence (Ampere+):**

A100 introduced a feature: you can designate a region of global memory as "persisting" in L2. L2 treats that region as higher-priority for retention, preferring to evict non-persisting data first. Useful when a hot region of global memory (e.g., small lookup tables, attention weights) is reused across many kernel invocations.

**API:**

```cuda
cudaStreamAttrValue attr = {};
attr.accessPolicyWindow.base_ptr = ptr;
attr.accessPolicyWindow.num_bytes = size;
attr.accessPolicyWindow.hitRatio = 1.0;
attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
```

Inside `size` bytes starting at `ptr`, L2 treats accesses as "persisting" — stays cached even under pressure. Outside the window, accesses are "streaming" — evicted immediately.

**When to use:**

- **Attention-style workloads:** Query/key/value matrices are read many times across different iterations. Pinning them in L2 avoids rereading from HBM.
- **Iterative algorithms** where the same coefficient tables are consulted across iterations.
- **Graph traversal** where node features are accessed randomly — keeping them in L2 avoids the HBM penalty.

**Effect:**

For an attention-heavy transformer block, persisting the KV cache in L2 can yield 20–40% performance improvement on H100 compared to default caching.

**Caveat:**

- **Limited size.** Only useful if the working set fits in (some fraction of) L2. If you persist more than ~half of L2, you'll evict other useful things.
- **Per-stream setting.** Different kernels in the same stream share the policy.

**Profiling:**

Nsight Compute reports L2 cache hit rate per kernel. A low hit rate on data you expected to be reused suggests the data is being evicted — either increase persisting size or reduce total working set.

**Interview insight:** L2 persistence is a 2020+ feature that experienced CUDA engineers use for advanced optimisation. Knowing it exists and when it helps is a strong senior signal; few textbooks cover it.
