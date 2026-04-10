# Libraries and Kernel Fusion — Interview Questions

**Subject:** CUDA Optimisation
**Topic:** cuBLAS, cuDNN, Thrust, CUB, JIT, Kernel Fusion
**Difficulty tiers:** Fundamentals / Intermediate / Advanced

---

## Fundamentals

### Q1. What are cuBLAS, cuDNN, Thrust, and CUB, and when should you use each?

**Answer:**

**cuBLAS:**

- NVIDIA's BLAS (Basic Linear Algebra Subprograms) implementation for GPUs.
- Provides matrix and vector operations: `gemm` (matrix multiply), `gemv` (matrix-vector), `axpy`, `dot`, etc.
- Hand-tuned by NVIDIA engineers for each architecture.
- Use when: any dense linear algebra. Don't write your own GEMM unless you're an expert.

**cuDNN:**

- NVIDIA's deep learning primitives library.
- Provides convolutions (forward, backward), pooling, normalisation, RNNs, attention.
- Powers PyTorch, TensorFlow, JAX, and almost every other deep learning framework.
- Use when: deep learning workloads. Frameworks call cuDNN under the hood; you rarely call it directly.

**Thrust:**

- C++ template library for parallel algorithms, modelled after the C++ STL.
- Provides `sort`, `reduce`, `scan`, `transform`, `for_each`, etc.
- Includes both host and device implementations of the same algorithms.
- Use when: high-level data-parallel operations on arrays/vectors. Productive for sorting, reductions, filtering.

**CUB (CUDA UnBound):**

- Lower-level building blocks for device-wide and warp-wide operations.
- Provides primitives like `BlockReduce`, `WarpReduce`, `BlockScan`, `DeviceRadixSort`.
- Used internally by Thrust; can be used directly when you need more control or performance.
- Use when: writing high-performance kernels and you need the fastest possible reduction or scan within a block.

**Other notable libraries:**

- **cuFFT:** Fast Fourier Transform.
- **cuSPARSE:** Sparse matrix operations.
- **cuRAND:** Random number generation.
- **NCCL:** Multi-GPU collective communication.
- **CUTLASS:** Template library for matrix multiply and convolution kernels — used to build cuBLAS internals; also usable directly when you need custom matrix ops.

**Why use libraries:**

1. **Hand-tuned performance.** Library kernels are tuned for each GPU generation. Writing your own is unlikely to match.

2. **Maintenance.** New GPUs get new optimised kernels via library updates without recompilation.

3. **Correctness.** Edge cases (small matrices, boundary handling) are correctly handled.

**When to write your own kernel:**

1. **Your operation is novel.** Not in any library.
2. **You have specific optimisation opportunities** (fusion with other ops, custom data layouts) the library can't exploit.
3. **You need a specific behaviour** the library doesn't expose.

**Interview insight:** A candidate who reaches for libraries first (rather than rewriting GEMM from scratch) shows they understand "don't rewrite what's already optimised". The follow-up — "but here's when I would write a custom kernel" — shows balance.

### Q2. How do deep learning frameworks use cuDNN and cuBLAS?

**Answer:**

PyTorch, TensorFlow, JAX, and other frameworks delegate the heavy lifting to cuDNN and cuBLAS. Most operations a user invokes (e.g., `torch.matmul`, `torch.nn.Conv2d.forward`) translate into one or more cuDNN or cuBLAS calls.

**Example — matmul:**

`torch.matmul(A, B)` for dense GPU tensors → `cublasSgemm` (or `cublasGemmEx` for mixed precision). The framework handles dispatching, tensor layout, and any preprocessing; the actual compute is in cuBLAS.

**Example — convolution:**

`torch.nn.Conv2d(input)` → `cudnnConvolutionForward`. cuDNN provides several algorithms (Winograd, FFT-based, GEMM-based) and automatically picks the best one for the given input size and device.

**Algorithm selection:**

cuDNN has multiple implementations of convolution. The framework can either:

1. **Trust cuDNN's heuristics:** ask cuDNN to pick. Fast and usually good.

2. **Explicitly benchmark:** PyTorch's `torch.backends.cudnn.benchmark = True` runs each algorithm once on the specific input shape and picks the fastest. Slow on the first iteration; fastest steady-state. Default for static input shapes.

3. **Deterministic mode:** `torch.backends.cudnn.deterministic = True` restricts to deterministic algorithms. Slightly slower but reproducible.

**Tensor core support:**

cuDNN and cuBLAS automatically use tensor cores when:
- The data type is supported (FP16, BF16, TF32, FP8).
- The matrix dimensions are multiples of 8 or 16 (depending on the operation).
- The compute capability is sufficient (Volta+).

`torch.cuda.matmul.allow_tf32 = True` enables TF32 mode (Ampere+) which lets FP32 matmul use tensor cores at the cost of slightly reduced precision.

**Why you should care:**

- Tuning batch size and tensor dimensions to be tensor-core-friendly can give 2–4× speedup.
- Pad to multiples of 8 or 16 (sometimes 64 for FP8).
- Avoid odd batch sizes (e.g., 31, 17) — pad to round numbers.

**The framework operator dispatch:**

PyTorch's dispatcher routes a tensor operation through several layers: backend selection (CUDA vs CPU), data type, then to the underlying kernel. For most ops, the kernel is in cuDNN, cuBLAS, or a built-in PyTorch CUDA implementation (in `aten/src/ATen/native/cuda`).

**Interview insight:** Knowing that frameworks delegate to cuDNN/cuBLAS, and that batch sizes / tensor shapes affect tensor core eligibility, shows production ML engineering experience. Beginners often don't connect "my model is slow" with "my batch size is 31".

### Q3. What is "kernel fusion" and why is it important?

**Answer:**

**Kernel fusion** is the optimisation of combining multiple separate kernel launches into a single fused kernel. Instead of launching N small kernels, launch one larger kernel that does the work of all N.

**Why it matters:**

1. **Reduced launch overhead.** N launches × ~5 μs each becomes 1 launch.

2. **Memory traffic reduction.** Without fusion, kernel A writes its output to global memory, kernel B reads it. With fusion, the intermediate value stays in registers — never touches HBM. For memory-bound workloads, this can be 5–10× speedup.

3. **Better cache behaviour.** Fused operations may share cache lines.

4. **Reduced kernel scheduling overhead.** The scheduler picks one big kernel instead of many small ones.

**Example — element-wise operations:**

```python
# Without fusion (3 kernel launches, 3× memory traffic):
a = torch.relu(x)
b = a + 1
c = b * 2
```

Each operation reads its input from global memory and writes the output. For a tensor of N elements:
- relu: read N, write N → 2N traffic.
- add: read N, write N → 2N traffic.
- mul: read N, write N → 2N traffic.
- Total: 6N memory ops.

Fused:
```python
c = torch.compile(lambda x: ((torch.relu(x) + 1) * 2))(x)
```

A single kernel reads N, computes everything in registers, writes N. Total: 2N memory ops. **3× less memory traffic.**

For memory-bound code (which most element-wise ops are), this is a 3× speedup.

**Where fusion happens:**

1. **Compiler-level (XLA, JAX, TorchInductor):** The compiler analyses the computation graph and fuses adjacent ops automatically.

2. **Framework-level:** PyTorch has fused kernels for common patterns (`torch.nn.functional.layer_norm`, `torch.nn.functional.softmax`).

3. **Hand-written:** Custom CUDA kernels that do multiple operations in one launch.

4. **Triton:** A Python DSL for writing fused CUDA-like kernels at a higher level than C++.

5. **CUDA graphs:** Not exactly fusion, but reduces launch overhead by combining many launches into one graph launch.

**When fusion doesn't help:**

1. **Compute-bound operations.** Already saturating compute; reducing memory traffic doesn't help much.

2. **Operations with very different compute needs.** Fusing two ops where one needs lots of registers and the other doesn't may force suboptimal compromise.

3. **Operations needing global synchronisation in between.** Can't fuse across a barrier.

**Modern frontier:**

PyTorch 2.0 introduced `torch.compile`, which uses TorchInductor to fuse element-wise and reduction operations automatically. Typical speedup: 30–50% for inference, 10–30% for training. JAX has had this via XLA for years.

**Interview insight:** A candidate who can articulate the memory-traffic argument for fusion (not just "fewer launches") shows real understanding. The launch overhead is rarely the binding constraint; memory traffic usually is.

---

## Intermediate

### Q4. What is Thrust, and how does it compare to writing custom CUDA kernels?

**Answer:**

**Thrust** is a C++ template library that provides STL-like parallel algorithms for both CPU (OpenMP) and GPU (CUDA). It's bundled with the CUDA toolkit.

**Style:**

```cuda
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>

thrust::device_vector<int> d_vec = h_vec;  // copy host vector to device
thrust::sort(d_vec.begin(), d_vec.end());
int sum = thrust::reduce(d_vec.begin(), d_vec.end(), 0);
```

**Pros:**

1. **High-level, productive.** Algorithms are one-liners. No need to write kernels for sort, reduce, scan, transform.

2. **Correctness.** The library handles edge cases (empty containers, odd sizes, boundary handling) correctly.

3. **Cross-platform.** The same code can run on CPU and GPU by swapping `device_vector` for `host_vector`.

4. **Composable.** Algorithms compose with iterators, transform iterators, function objects.

**Cons:**

1. **Performance ceiling.** Thrust is fast but not always optimal. A hand-tuned kernel for a specific use case can be 20–50% faster. For inner-loop performance-critical code, custom kernels win.

2. **Compile time.** Heavy use of templates leads to long compile times.

3. **Debugging.** Errors deep in template instantiation are hard to read.

4. **Limited customisation.** If your operation is unusual or needs fusion with other ops, Thrust may not have a way to express it.

**When to use Thrust:**

- **Prototyping.** Get a working GPU implementation quickly.
- **Standard algorithms.** Sort, reduce, scan, transform are well-served.
- **One-off computations.** Not in the hot path; correctness and clarity matter.
- **Building blocks.** Use Thrust for parts of a kernel where it shines, custom code for the hot inner loop.

**When to skip Thrust:**

- **Inner loops needing maximum performance.** Hand-tune.
- **Operations with custom data layouts.** Thrust assumes flat arrays.
- **Tight coupling with other custom code.** Easier to write everything in a single kernel.

**Comparison example — reduction:**

Thrust:
```cuda
int sum = thrust::reduce(d_vec.begin(), d_vec.end());
```

Custom kernel: ~50 lines of C++, with bank-conflict-free shared memory tree reduction. Maybe 10–30% faster than Thrust on optimal-size inputs. For a one-off use, the custom version isn't worth the effort.

**Interview insight:** Knowing Thrust exists and when to use it (vs writing a custom kernel) is a productivity signal. Candidates who hand-write everything are slow; those who use libraries appropriately are productive.

### Q5. What is CUB, and when would you use it instead of Thrust?

**Answer:**

**CUB (CUDA UnBound)** is a lower-level CUDA primitive library that provides reusable building blocks at the **block, warp, and device** levels. Thrust is built on top of CUB.

**What CUB provides:**

1. **`BlockReduce`**: efficient reduction within a thread block.
2. **`WarpReduce`**: reduction within a warp using shuffles.
3. **`BlockScan`**, **`WarpScan`**: prefix sums.
4. **`DeviceRadixSort`**, **`DeviceMergeSort`**: device-wide sorting.
5. **`DeviceReduce`**, **`DeviceScan`**: device-wide reductions and scans.
6. **`DeviceHistogram`**: histogram primitives.
7. **`DeviceSelect`**: stream compaction.
8. **`BlockExchange`**, **`BlockRadixSort`**: data layout transformations within a block.

**When to use CUB instead of Thrust:**

1. **Inside a custom kernel.** You're writing a kernel and need a reduction or scan as part of it. CUB's `BlockReduce<int, 256>::Reduce(...)` can be called inside your kernel; Thrust can only be called from the host.

2. **Maximum performance.** CUB primitives are typically 1.5–3× faster than equivalent Thrust calls because they avoid Thrust's wrapping overhead.

3. **More control.** CUB exposes parameters like the algorithm variant (`BLOCK_REDUCE_RAKING`, `BLOCK_REDUCE_WARP_REDUCTIONS`) for explicit tuning.

4. **Building higher-level abstractions.** Libraries that need their own customised primitives use CUB rather than Thrust.

**Example — block reduction in a custom kernel:**

```cuda
#include <cub/cub.cuh>

__global__ void my_kernel(float *input, float *output, int N) {
    typedef cub::BlockReduce<float, 256> BlockReduce;
    __shared__ typename BlockReduce::TempStorage temp_storage;

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float val = (tid < N) ? input[tid] : 0;

    float aggregate = BlockReduce(temp_storage).Sum(val);

    if (threadIdx.x == 0) {
        output[blockIdx.x] = aggregate;
    }
}
```

A few lines of CUB; otherwise this would be 30+ lines of hand-tuned shared memory tree reduction.

**CUB vs Thrust performance:**

For device-wide operations, Thrust calls into CUB internally. The difference is mostly the API overhead — Thrust handles vector copying, Iterator wrapping, etc. For most users, Thrust is fast enough; CUB is for the cases where every microsecond matters.

**When to skip both:**

When you need a highly customised primitive that neither library provides — for example, a reduction with a custom binary operator that doesn't compose well with library APIs. Hand-write a kernel.

**Interview insight:** Knowing both Thrust and CUB and understanding the difference (CUB is lower-level, callable from kernels; Thrust is higher-level, host-side) shows depth.

### Q6. How does Triton (the CUDA-like Python DSL) differ from raw CUDA, and when would you use it?

**Answer:**

**Triton** is a Python-based DSL for writing GPU kernels at a high level. It compiles to PTX via LLVM. Designed by OpenAI, now maintained by them and contributors.

**What it looks like:**

```python
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, z_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    z = x + y
    tl.store(z_ptr + offsets, z, mask=mask)

# Launch
n = 1024 * 1024
x, y = ..., ...
z = torch.empty_like(x)
grid = lambda meta: (triton.cdiv(n, meta['BLOCK_SIZE']),)
add_kernel[grid](x, y, z, n, BLOCK_SIZE=1024)
```

**Key features:**

1. **Block-centric programming model.** Write code for one "program" (block); Triton handles the grid.

2. **Vector operations within a block.** `tl.arange(0, BLOCK_SIZE)` is a vector of indices; `tl.load(ptr + offsets)` loads a vector of values. The compiler vectorises across the warp automatically.

3. **Mask-based bounds handling.** Mask loads and stores instead of explicit if-then-else. Cleaner than CUDA's pattern.

4. **Compile-time constants (`tl.constexpr`).** The compiler specialises kernels for specific block sizes, allowing optimisations like loop unrolling.

5. **JIT compilation.** Kernels are compiled the first time they're called. Triton caches compiled kernels for subsequent calls.

**Comparison to CUDA:**

| Property | Raw CUDA C++ | Triton |
|---|---|---|
| Language | C++ | Python |
| Programming level | Per-thread (SIMT) | Per-block (vector) |
| Compile time | Long | Short (JIT) |
| Performance ceiling | Highest | ~95% of CUDA |
| Productivity | Lower | Higher |
| Toolchain | nvcc, nsight, gdb | Python, simple |
| Auto-vectorisation | No (you write SIMT) | Yes (compiler vectorises) |
| Debugging | Painful | Good |

**Where Triton shines:**

1. **Custom fused kernels for ML workloads.** Triton has become the standard for hand-written ML kernels at companies like OpenAI, Meta, etc.

2. **Faster iteration.** JIT and Python integration mean faster development cycles than CUDA C++.

3. **Tunable kernels.** Triton has an `autotune` mechanism that tries multiple block sizes and picks the best for the input size.

4. **Integration with PyTorch.** Triton kernels can be called directly from PyTorch with minimal boilerplate.

**Where CUDA wins:**

1. **Maximum absolute performance.** A perfectly hand-tuned CUDA C++ kernel can edge out Triton by 5–15%.

2. **Complex algorithms.** Triton's vector model doesn't fit all patterns. Some kernels need fine-grained per-thread control.

3. **Existing codebases.** Existing CUDA C++ code is in C++; rewriting in Triton is a big effort.

4. **Non-PyTorch contexts.** Triton's tight PyTorch integration is a feature, but if you're not using PyTorch, raw CUDA may be cleaner.

**Real-world adoption:**

- **PyTorch's TorchInductor** (the backend of `torch.compile`) emits Triton code for fused operations.
- **OpenAI's GPT serving** uses many custom Triton kernels.
- **FlashAttention-2 and FlashAttention-3** are written in Triton (and CUDA).

**Interview insight:** Triton is the modern way to write custom GPU kernels for ML. A candidate who has used it (or knows it exists and what role it plays) signals current ML systems engineering. The "old way" of always writing CUDA C++ is increasingly unnecessary.

---

## Advanced

### Q7. Describe how cuBLAS picks algorithms for GEMM, and how to use cublasGemmEx for control.

**Answer:**

cuBLAS provides several GEMM algorithms internally, optimised for different shapes, sizes, and data types. The selection process is complex and depends on:

1. **Matrix sizes (M, N, K).**
2. **Data type** (FP32, FP16, BF16, FP8, INT8).
3. **Tensor core eligibility** (alignment, sizes).
4. **GPU architecture.**
5. **Memory layout** (row vs column major).

**Default behaviour:**

`cublasGemm` uses heuristics to pick an algorithm. The heuristic is good but not optimal for every case.

**Explicit control with `cublasGemmEx`:**

```cuda
cublasGemmEx(
    handle,
    CUBLAS_OP_N, CUBLAS_OP_N,
    M, N, K,
    &alpha,
    A, CUDA_R_16F, lda,    // A is FP16
    B, CUDA_R_16F, ldb,    // B is FP16
    &beta,
    C, CUDA_R_32F, ldc,    // C is FP32 (mixed precision)
    CUDA_R_32F,             // compute precision
    CUBLAS_GEMM_DEFAULT_TENSOR_OP   // algorithm hint
);
```

The `compute precision` and `algorithm` parameters give control:

- **Compute precision:** the precision used for accumulation. For mixed precision, FP32 accumulator with FP16 inputs.

- **Algorithm hint:** `CUBLAS_GEMM_DEFAULT`, `CUBLAS_GEMM_DEFAULT_TENSOR_OP`, or specific algorithm enums (`CUBLAS_GEMM_ALGO0_TENSOR_OP` through `CUBLAS_GEMM_ALGO15_TENSOR_OP`). The "TENSOR_OP" variants use tensor cores.

**Algorithm enumeration:**

To find the fastest algorithm for your specific shapes:

```cuda
cublasGemmAlgo_t algo;
for (int i = 0; i < CUBLAS_GEMM_NUM_ALGOS; i++) {
    cublasGemmEx(..., (cublasGemmAlgo_t)i);
    // measure time
    if (best_time) algo = i;
}
```

This is manual autotuning. Some applications (Krait, custom ML stacks) do this once at startup and cache the best algorithm per shape.

**`cublasLt` (cuBLAS Light):**

A newer, more configurable cuBLAS API introduced in CUDA 10.1. Allows finer control:

```cuda
cublasLtMatmulDesc_t desc;
cublasLtMatmulPreference_t pref;
cublasLtMatmulHeuristicResult_t result;

// Configure descriptor
cublasLtMatmulDescCreate(&desc, computeType, scaleType);
cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
// ...

// Get heuristic recommendations
cublasLtMatmulPreferenceCreate(&pref);
cublasLtMatmulAlgoGetHeuristic(handle, desc, ..., 1, &result, &count);

// Execute
cublasLtMatmul(handle, desc, &alpha, A, ..., B, ..., &beta, C, ..., D, ..., &result.algo, ...);
```

cublasLt supports more features (epilogue fusion — applying activation functions to GEMM output, bias addition fused with the matmul, etc.).

**Epilogue fusion:**

A common optimisation: instead of `gemm`, then a separate `relu(gemm + bias)`, fuse all three. cublasLt's `CUBLASLT_EPILOGUE_RELU_BIAS` does this in a single kernel — huge win for transformer FFN layers.

**Interview insight:** Knowing about cublasLt and epilogue fusion shows current ML systems experience. Older cuBLAS APIs are still common but cublasLt is the modern path.

### Q8. What is "FlashAttention" and why is it a big deal?

**Answer:**

**FlashAttention** (Dao et al., 2022) is an algorithm for computing transformer attention that's faster and uses less memory than the standard implementation. It's now the de facto attention implementation in PyTorch, JAX, and most ML frameworks.

**The problem with standard attention:**

The attention operation is `softmax(Q × K^T) × V`. Standard implementation:
1. Compute `S = Q × K^T` — produces an N × N matrix where N is sequence length.
2. Compute `P = softmax(S)` — same shape.
3. Compute `O = P × V`.

For sequence length N, the intermediate `S` and `P` are O(N²) — for N = 4096, that's 16M elements, ~64 MB in FP32. Reading and writing this huge matrix dominates memory bandwidth.

**FlashAttention's idea:**

Tile the computation so that the intermediate `S` and `P` matrices never materialise in HBM. Instead, compute attention block-by-block, keeping intermediates in shared memory.

**The algorithmic trick:**

Standard softmax requires the maximum value of the row (for numerical stability) and the sum of exponentials. Both seem to require seeing the whole row before producing any output.

FlashAttention uses a "running" softmax that computes incrementally as more of the row is seen, with rescaling on each new tile. The intermediate state is small (per-row max and sum) and stays in registers.

**The savings:**

- **Memory:** Intermediate S and P never materialise in HBM. Memory complexity drops from O(N²) to O(N).
- **Speedup:** 2–5× faster than standard attention because of dramatically reduced memory traffic.
- **Longer contexts:** Models can train and infer with much longer sequences than before.

**Versions:**

- **FlashAttention v1 (2022):** Initial algorithm, ~2-3× speedup over standard attention.
- **FlashAttention v2 (2023):** Better work distribution across SMs, ~2× over v1.
- **FlashAttention v3 (2024):** Optimised for Hopper, uses asynchronous TMA and warp specialisation, near-peak hardware utilisation.

**Implementation:**

Hand-written CUDA C++ (and now Triton). The original implementation is in CUDA; later versions have Triton implementations for accessibility.

**Why this matters:**

1. **Long-context LLMs.** Models with 128K+ token contexts (Claude, GPT-4) rely on FlashAttention to make this feasible.

2. **Training cost reduction.** A 2-3× speedup on attention reduces training cost by ~30% for transformer training, which is dominated by attention compute.

3. **Inspiration for other fused kernels.** The "compute large operation in tiles, never materialise full intermediates" pattern has inspired many other ML kernels.

**Use:**

In modern PyTorch, FlashAttention is the default for `scaled_dot_product_attention` when the conditions are met (FP16 or BF16, supported sequence lengths, etc.). You don't usually call it directly — the framework dispatches to it.

**Interview insight:** FlashAttention is a 2022+ classic in ML systems engineering. Knowing what it is and why it matters signals you track the field. Bonus points for knowing it's in CUDA + Triton and can articulate the "tile to avoid materialisation" trick.

### Q9. What is the difference between "AOT compilation" and "JIT compilation" for CUDA kernels?

**Answer:**

**AOT (Ahead-Of-Time) compilation:**

The kernel is compiled to GPU machine code at build time (when you run `nvcc`). The result is included in the binary as SASS for specific architectures or as PTX for forward compatibility.

- **Pros:** No startup overhead. Kernel runs at full speed from the first call.
- **Cons:** Kernel code is fixed. Cannot specialise for runtime parameters or shapes.

**JIT (Just-In-Time) compilation:**

The kernel is compiled when first called, with knowledge of runtime parameters. The compiled binary is cached for subsequent calls.

- **Pros:** Can specialise for specific input shapes, sizes, types. Often produces faster code than generic AOT versions.
- **Cons:** First call is slow (compilation latency). Cache is needed to avoid recompiling.

**Where each is used:**

- **`nvcc` produces AOT** by default. Most CUDA C++ code is AOT.

- **PTX is partially JIT.** The PTX-to-SASS step happens on first run on a new GPU, but the high-level CUDA → PTX step is AOT.

- **Triton is fully JIT.** Each call with new shapes triggers compilation. Triton caches compiled kernels in `~/.triton/cache`.

- **TorchInductor (PyTorch 2.0)** is JIT. It analyses the PyTorch code at runtime, generates Triton kernels, compiles them, and caches.

- **TensorRT** is mostly AOT. The engine is compiled offline for the target GPU and serialised; runtime just loads and executes.

**Specialisation example:**

A generic `gemm(M, N, K)` doesn't know M, N, K at compile time. AOT compilation produces code that handles any sizes — necessarily including bounds checks, dynamic loop bounds, and conservative tiling.

A JIT-compiled `gemm_4096_4096_4096` has constant sizes baked in. The compiler can:
- Unroll loops fully.
- Eliminate bounds checks.
- Pick optimal tile sizes.
- Use compile-time constants for stride calculations.

The specialised version is typically 10-30% faster than the generic AOT version on the specific input size.

**Caching:**

JIT compilation must be cached, otherwise the first run is too slow. Triton, TVM, and PyTorch all cache compiled kernels keyed on (kernel signature, parameters, GPU architecture).

**Tradeoffs:**

| Property | AOT | JIT |
|---|---|---|
| First-run latency | None | Significant |
| Steady-state speed | Slightly slower | Slightly faster |
| Binary size | Larger (multiple architectures) | Smaller (PTX, on-demand) |
| Compile-time cost | High at build | Distributed across runs |
| Tooling | Mature | Emerging |

**Modern trend:**

ML deployment is moving toward JIT for flexibility (dynamic shapes, model variants) and AOT for production (fixed shapes, known target). Many frameworks support both modes.

**Interview insight:** A candidate who knows the AOT/JIT trade-offs and can name examples (Triton JIT, TensorRT AOT) shows understanding of the modern ML compilation landscape.

### Q10. What is "kernel autotuning" and how do you implement it?

**Answer:**

**Kernel autotuning** is the process of trying multiple variants of a kernel (different block sizes, tile dimensions, vectorisation strategies) and selecting the fastest for a given input.

**Why it's needed:**

A kernel's performance depends on many parameters: block size, shared memory layout, register usage, tile dimensions, etc. The optimal values depend on:
- The input shape and size.
- The GPU architecture.
- The data type.

There's no analytical formula for the best parameters. The reliable approach is to **try and measure**.

**Implementation patterns:**

**1. Manual table:**

```cuda
struct Config {
    int block_size;
    int tile_m, tile_n, tile_k;
    int unroll;
};

Config configs[] = {
    {128, 32, 32, 8, 4},
    {256, 32, 32, 8, 4},
    {256, 64, 64, 8, 8},
    {512, 64, 64, 16, 4},
    // ...
};

Config best = configs[0];
float best_time = INFINITY;
for (Config c : configs) {
    float t = run_with_config(c, args);
    if (t < best_time) {
        best_time = t;
        best = c;
    }
}
// Use 'best' from now on
```

For each configuration, you typically need a separate kernel template instantiation.

**2. Triton autotune:**

```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 128}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 256}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 256}, num_warps=8),
        triton.Config({'BLOCK_SIZE': 512}, num_warps=8),
    ],
    key=['n']
)
@triton.jit
def my_kernel(...):
    ...
```

Triton automatically tries each config the first time `my_kernel` is called with a particular `n`, then uses the best one for subsequent calls. Configs are cached per (kernel, key) pair.

**3. CUTLASS profiler:**

CUTLASS comes with a profiler that benchmarks all GEMM algorithms across many shape combinations and produces a database of "best algorithm for each shape". cuBLAS uses similar techniques internally.

**4. ML-based autotuning:**

For very large search spaces, exhaustive search is impractical. ML-based tuners (like AutoTVM) use predictive models to guide the search, trying only the most promising configurations.

**Costs:**

- **First-run latency.** Autotuning is slow — trying 10 configs means running the kernel 10 times. For long-running apps this is amortised; for short scripts it can dominate.
- **Cache memory.** Caching tuned configs across runs requires persistent storage.
- **Combinatorial explosion.** Number of configs grows exponentially with parameters. Limit the search space carefully.

**When it's essential:**

1. **Library implementations.** cuBLAS, cuDNN, CUTLASS all use extensive autotuning to provide good performance across many shapes.

2. **Long-running services.** A serving system that handles many input shapes can autotune once per shape and use the cached results.

3. **HPC kernels with fixed shapes.** A simulation that always uses the same matrix sizes can autotune once.

**When to skip:**

1. **One-off computations.** The autotuning cost exceeds the benefit.
2. **Tight latency requirements.** First call must be fast; can't afford autotune.
3. **Highly dynamic shapes.** New shapes arrive constantly; cache doesn't help.

**Interview insight:** Knowing about autotuning, naming Triton's `@triton.autotune` and CUTLASS profiler, and understanding the trade-off (first-run cost vs steady-state speed) shows real performance engineering experience.
