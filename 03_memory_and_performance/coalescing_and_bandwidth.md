# Coalescing and Bandwidth — Interview Questions

**Subject:** CUDA Performance
**Topic:** Global Memory Coalescing, DRAM Bursts, Bandwidth Analysis
**Difficulty tiers:** Fundamentals / Intermediate / Advanced

---

## Fundamentals

### Q1. What is global memory coalescing?

**Answer:**

**Coalescing** is the GPU memory subsystem's ability to combine multiple thread accesses into a single memory transaction.

When the 32 threads of a warp issue a memory load, the hardware looks at the addresses they want to access. If they form a contiguous, naturally-aligned 128-byte region, the hardware issues **one transaction** for all 32 threads. Otherwise, it must issue multiple transactions to cover the requested addresses.

**The ideal pattern:**

```cuda
int tid = blockIdx.x * blockDim.x + threadIdx.x;
float val = data[tid];
```

Threads 0–31 of any warp access addresses `data[base+0]` through `data[base+31]` — exactly 128 bytes (32 × 4 bytes). The hardware issues one 128-byte cache line load. Bandwidth utilisation is 100%.

**Worst case — 32 random addresses:**

```cuda
float val = data[indices[tid]];
```

Each thread might want a different cache line. The hardware issues up to 32 separate transactions. Bandwidth utilisation drops to ~3% (32 × 4 bytes wanted / 32 × 128 bytes transferred).

**Why this matters:**

A modern GPU's compute units can consume data at hundreds of GB/s. The HBM memory provides 1500–3000 GB/s peak. If your kernel uses only 3% of that, you're effectively running at 50–100 GB/s — slower than a CPU's main memory.

Coalescing is the single most important factor for memory-bound CUDA kernels.

### Q2. What does a "cache line" look like on a GPU, and how does it affect coalescing?

**Answer:**

NVIDIA GPUs use **128-byte cache lines** in L1 and L2. The minimum unit transferred between L2 and HBM is one cache line.

**Implications:**

1. **Even one byte loaded triggers a 128-byte fetch.** Reading a single byte at address `0x1000` brings the entire 128-byte cache line `[0x1000, 0x1080)` into L2.

2. **Coalesced warp loads = exactly one cache line.** 32 threads × 4 bytes = 128 bytes = one cache line. Perfect efficiency.

3. **Misaligned loads cross cache lines.** A warp load starting at offset 4 (instead of 0) covers bytes [4, 132), spanning two cache lines. The hardware must issue two transactions, halving effective bandwidth.

4. **Strided loads scatter across many cache lines.** A stride-2 load (`data[2*tid]`) accesses bytes 0, 8, 16, ..., 248 — 32 different addresses spanning two cache lines. Two transactions, half the bandwidth, half the cache lines hold useful data.

5. **A stride of 32 or more means each thread is in its own cache line.** Worst case: 32 transactions per warp.

**Aligned vs unaligned base address:**

A warp load is "naturally aligned" if its starting address is a multiple of 128. The CUDA `cudaMalloc` allocator returns memory aligned to at least 256 bytes, so the start of any allocated buffer is fine. Misalignment usually arises from offsetting into a buffer with a non-multiple-of-128 stride.

**Example:**

```cuda
float *data = ...;  // aligned to 256 bytes
int tid = blockIdx.x * blockDim.x + threadIdx.x;

float v1 = data[tid];        // aligned, 1 transaction per warp
float v2 = data[tid + 1];    // misaligned by 4 bytes — 2 transactions per warp
float v3 = data[tid * 2];    // strided — 2 transactions per warp
```

The middle one is a common bug — accessing element-shifted neighbours (e.g., for finite differences) drops bandwidth by half if you don't compensate.

**Mitigation:** for slightly-misaligned strided patterns, load the base-aligned region into shared memory first, then access from shared memory. The shared memory access cost is much lower than the wasted bandwidth.

### Q3. How do you compute "achieved bandwidth" for a kernel?

**Answer:**

**Achieved bandwidth** = (bytes transferred) / (kernel time).

**Bytes transferred** is the total of useful reads + useful writes from global memory. A kernel that reads N floats and writes N floats moves `2 × N × 4` bytes = 8N bytes total.

**Kernel time** is the wall-clock duration of the kernel execution, measured via CUDA events:

```cuda
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start);
my_kernel<<<g, b>>>(args);
cudaEventRecord(stop);
cudaEventSynchronize(stop);

float ms;
cudaEventElapsedTime(&ms, start, stop);
```

**Example calculation:**

A kernel processes N = 10^7 floats (read input, write output):
- Bytes = 2 × 10^7 × 4 = 8 × 10^7 bytes = 80 MB.
- Kernel time = 0.5 ms = 5 × 10^-4 s.
- Bandwidth = 80 × 10^6 / 5 × 10^-4 = 1.6 × 10^11 B/s = **160 GB/s**.

**Compare to peak:**

A100 peak HBM2e bandwidth = ~1550 GB/s. Achieved 160 GB/s = 10% efficiency. Either uncoalesced access or other inefficiencies — investigate.

A well-tuned coalesced bandwidth-bound kernel should hit 75–90% of peak. Lower means there's optimisation headroom.

**What "useful" means:**

If your kernel reads N floats but the hardware actually fetches 8N (because each load is uncoalesced and pulls a full cache line), the *transferred* bandwidth is 8N × 4 = 32N bytes — but only N × 4 are useful. Achieved bandwidth as defined above gives 4N (the useful amount), and you've actually consumed 32N of memory bandwidth — your effective use of HBM is 1/8.

**Profiling tools:**

Nsight Compute reports:
- `dram__bytes_read.sum.per_second` — actual HBM read traffic.
- `dram__bytes_write.sum.per_second` — actual HBM write traffic.
- `gpc__cycles_elapsed.avg.pct_of_peak_sustained_active` — utilisation.
- "Memory Workload Analysis" section — full breakdown of where the bandwidth went.

A candidate who can describe how to compute achieved bandwidth and compare it to peak shows quantitative thinking about CUDA performance.

---

## Intermediate

### Q4. What is the difference between "structure of arrays" (SoA) and "array of structures" (AoS), and why does it matter for CUDA?

**Answer:**

**Array of structures (AoS):**

```cuda
struct Particle { float x, y, z, vx, vy, vz, mass; };
Particle particles[N];
// Thread tid accesses particles[tid].x — one element of each struct
```

**Structure of arrays (SoA):**

```cuda
struct ParticleSystem {
    float *x, *y, *z, *vx, *vy, *vz, *mass;
};
ParticleSystem particles;
// Thread tid accesses particles.x[tid] — one array per field
```

**The difference for CUDA:**

In AoS, thread 0 reads `particles[0].x`, thread 1 reads `particles[1].x`, etc. The addresses are separated by `sizeof(Particle)` = 28 bytes (assuming 7 floats). 32 threads cover 32 × 28 = 896 bytes, spanning 7 cache lines. Each cache line holds only 4 useful floats (one per `.x` field) and 24 wasted bytes — most of the bandwidth is wasted.

In SoA, thread tid reads `particles.x[tid]`. 32 threads cover 32 × 4 = 128 bytes — exactly one cache line, fully used. **Coalesced.**

**Performance impact:**

For our 7-float Particle, AoS uses 7× more memory bandwidth than SoA per useful element. On a memory-bound kernel, this can mean a **7× performance difference**.

**When AoS is OK:**

If all threads access most fields of the same struct, the cache line brought in for one field's read serves the others. AoS in this case is fine. But this is rare in practice — usually a kernel only needs a few fields per particle.

**Dilemma — code clarity:**

AoS is more natural in C/C++. Code reads `particle.position.x` rather than `positions_x[i]`. Programmers often write AoS first and only switch to SoA when they discover performance problems.

**Hybrid: SoA-of-AoS or "AoSoA":**

A compromise that groups N particles into a struct and stores the structs as an array. With N = warp size, each AoSoA element holds 32 contiguous values per field — coalesced access works on `tile.x[tid_in_tile]`. Used in some scientific computing libraries.

**Real-world example — molecular dynamics:**

Molecular dynamics codes (LAMMPS, Gromacs, AMBER) all evolved from AoS layouts to SoA for GPU performance. The transition was a major refactoring that yielded 5–10× speedups on real workloads. SoA is now considered the default for any high-performance GPU code.

**Interview insight:** The AoS vs SoA question is a classic CUDA performance test. A candidate who immediately reaches for SoA when designing GPU data structures shows internalised knowledge.

### Q5. Why are cache lines 128 bytes and not (say) 64 bytes on GPUs?

**Answer:**

The 128-byte cache line size matches the warp's natural memory request: **32 threads × 4 bytes per thread = 128 bytes**.

**Design considerations:**

1. **Match the warp size.** A coalesced warp access fetches exactly one cache line. Smaller cache lines would force two transactions for full warp loads; larger would waste bandwidth on partial fills.

2. **DRAM burst length.** HBM bursts are typically 32 or 64 bytes. A 128-byte cache line maps to 4 × 32-byte or 2 × 64-byte bursts, naturally aligned to bank boundaries. Smaller cache lines wouldn't fully exploit DRAM bursts.

3. **Tag overhead amortisation.** Each cache line carries metadata (valid, dirty, tag, replacement state). A larger line means fewer tags per unit of cached data — less metadata overhead.

4. **Spatial locality.** GPUs use cache lines mostly for short-lived spatial locality. 128 bytes captures a useful neighbourhood without being so large that prefetching wastes bandwidth.

**Why not 256 or 64?**

- **64 bytes (CPU-style):** Half the warp would need two transactions. Doubles transaction count, not great.
- **256 bytes:** Wasted bandwidth when threads of a warp use only the first half. No useful larger granularity for typical warp workloads.

**On CPUs, why 64?** CPU cores are scalar (one or a few threads) and access patterns are diverse. 64 bytes is a good balance between locality and wasted prefetching for single-thread access. GPUs have a wider "natural" access width and want larger lines.

**Cache line utilisation as a metric:**

Nsight Compute reports "cache line utilisation" — the fraction of bytes in fetched cache lines that the kernel actually used. 100% means perfectly coalesced. 50% means half the bytes in each line were wasted. 12.5% means each warp accessed only 4 bytes per cache line — terrible.

**Interview insight:** The 128-byte line size is one of those numbers every CUDA programmer should know. A candidate who can derive it from "32 threads × 4 bytes" shows they understand the principle, not just memorise the number.

### Q6. What is a "burst" in DRAM, and how does it interact with GPU memory access?

**Answer:**

**DRAM burst** is the smallest unit of data that DRAM transfers in one operation. Modern HBM and GDDR DRAMs have burst lengths of 16, 32, or 64 bytes.

**Why bursts exist:**

DRAM access has two parts:

1. **Row activation:** Charging a row of cells. Slow (~10 ns).
2. **Column read/write:** Reading bits from the activated row. Fast (~1 ns each), but only for cells in the same row.

Once a row is activated, multiple consecutive bits (or bytes) can be read very quickly. The "burst" is the chunk transferred per request — typically 32 or 64 bytes.

**Match with cache lines:**

A 128-byte GPU cache line consists of multiple bursts from the underlying DRAM. The memory controller issues a sequence of bursts to fill the cache line.

Crucially, **one cache line corresponds to one row activation**. Random access patterns that hit different rows pay the activation cost on every miss.

**Bank-level parallelism:**

DRAM is organised into banks. Different banks can be activated in parallel — accessing different rows in different banks doesn't serialise. A well-designed memory subsystem can keep many banks active concurrently, hiding row activation latency behind other work.

**GPU memory controllers** are optimised to extract bank-level parallelism: they reorder transactions to batch accesses to the same bank when possible (page-mode), and to interleave across banks for parallelism.

**When a workload defeats this:**

1. **All threads access the same bank.** No parallelism — serialised.
2. **Random access exceeds bank concurrency.** Each access is a row activation; latency dominates.
3. **Strided patterns that consistently hit the same bank.** Worst case.

**Software impact:**

Most CUDA programmers don't think about DRAM bursts directly — coalescing handles it. But understanding the model helps explain why:

- Sequential access is so much faster than random.
- Some kernels achieve well above "naive coalesced" because of opportunistic bank-level parallelism.
- Profiling tools report metrics like "DRAM throughput" and "DRAM utilization" — these reflect how well your kernel exploits bursts and bank parallelism.

**Interview insight:** The DRAM burst question is unusual in CUDA interviews but signals depth. A candidate who can explain row activation, banks, and how cache lines map to DRAM operations is operating at the hardware level, not just the API.

---

## Advanced

### Q7. A kernel reads N floats with a stride of 2. What is the achieved bandwidth efficiency, and how would you fix it?

**Answer:**

**Setup:** Each thread reads `data[tid * 2]`. 32 threads in a warp access addresses `[0, 8, 16, ..., 248]` — 32 4-byte values spanning 252 bytes.

**Cache line analysis:**

- 252 bytes spans 2 cache lines (each 128 bytes). The hardware issues 2 transactions per warp instead of 1.
- Each cache line carries 32 useful values (the 16 the warp needs, plus 16 in the gaps).
- Wait — actually, only 16 of the 32 thread-loads map to each cache line. So each cache line is fully used by 16 threads, but only every other 4-byte slot is what the warp wanted.

Let me redo: stride 2, so addresses are `0, 8, 16, ..., 248`. Cache line 0 is `[0, 128)`. The warp reads addresses 0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120 — 16 thread-loads, 64 useful bytes out of 128 in line 0. Same for line 1. So each line is **50% utilised**.

**Effective bandwidth efficiency:**

- Hardware fetches 256 bytes (2 lines).
- Useful bytes: 128 (32 threads × 4 bytes).
- Efficiency = 128 / 256 = **50%**.

**Compared to coalesced (stride 1) at 100% efficiency, stride 2 is 2× slower** for the same useful data.

**Larger strides:**

- Stride 4: useful 128 bytes / fetched 512 bytes = 25% efficiency. 4× slower.
- Stride 8: 12.5% efficiency. 8× slower.
- Stride 32 (each thread on its own cache line): ~3% efficiency. 32× slower.

**Fix 1 — restructure the data:**

If you can change the data layout, eliminate the stride. Often the stride is an artefact of layout (interleaved fields, multi-channel images, etc.) — refactor to interleave at warp granularity (SoA or AoSoA).

**Fix 2 — load via shared memory:**

Cooperatively load the strided region into shared memory using a coalesced pattern (each thread loads one element of a contiguous tile), then access from shared memory.

```cuda
__shared__ float tile[64];

int base = blockIdx.x * 64;
// Load 64 contiguous values into shared memory (coalesced)
if (threadIdx.x < 64) {
    tile[threadIdx.x] = data[base + threadIdx.x];
}
__syncthreads();

// Now access tile[threadIdx.x * 2] from shared memory
float val = tile[threadIdx.x * 2];
```

Shared memory access is 30× faster per access; the strided pattern is irrelevant once the data is in shared memory.

**Fix 3 — use warp shuffles for transpose:**

If the stride is exactly 2 and you actually want to read 2 different views of the same data (e.g., even and odd elements), load them with a coalesced pattern and use shuffles or shared memory to get the strided view.

**Fix 4 — let the hardware do its best:**

If none of the above works, modern GPUs (Ampere+) have improved memory paths that can handle some strided patterns better than the worst case. Profile and accept the bandwidth hit if no restructuring is possible.

**Interview insight:** Walking through this calculation step by step shows quantitative reasoning. A candidate who immediately says "stride 2 is 50% efficient because each warp fetches 2 cache lines" without working it out has either seen the question before or has internalised the model deeply.

### Q8. How does the GPU handle a 64-bit (8-byte) load by 32 threads?

**Answer:**

When 32 threads each load an 8-byte value (e.g., `double` or `int64_t`), the warp wants 32 × 8 = **256 bytes** of contiguous data — exactly **two 128-byte cache lines**.

**Coalesced 64-bit load:**

```cuda
double *data = ...;
int tid = blockIdx.x * blockDim.x + threadIdx.x;
double val = data[tid];  // 32 doubles = 256 bytes
```

The hardware issues **two 128-byte transactions** in parallel (different cache lines hit the same L2). Total: 1 transaction worth of latency, 2 cache lines worth of bandwidth.

**Comparison to two 32-bit loads:**

If you instead loaded two 4-byte halves:
```cuda
int *data_lo = ...;
int *data_hi = ...;
int lo = data_lo[tid];   // 1 transaction, 128 bytes
int hi = data_hi[tid];   // 1 transaction, 128 bytes
```
This would also be 2 transactions, 256 bytes total. Same as the 64-bit version.

**The key insight:** Wider data types are not slower per byte. The hardware handles 32-bit, 64-bit, and 128-bit (`float4`) loads efficiently as long as the access is naturally aligned and contiguous.

**128-bit loads (`float4`, `double2`, `int4`):**

```cuda
float4 *data = ...;
float4 val = data[tid];  // 32 × 16 bytes = 512 bytes = 4 cache lines
```

A vectorised load. 32 threads × 16 bytes = 512 bytes, fetched as 4 cache lines. Higher per-thread bandwidth, but the bottleneck is still cache line throughput.

**Why use vector types:**

1. **Better instruction-level parallelism.** A single `float4` load is one instruction handling 4 floats; a sequence of 4 `float` loads is 4 instructions. Fewer instructions = fewer dispatch slots = better throughput.

2. **Naturally larger transactions.** The hardware can sometimes pipeline larger loads more efficiently.

3. **Alignment guaranteed.** A `float4` is 16-byte aligned by the type rules, ensuring optimal alignment.

**When NOT to use:**

- Data isn't naturally a vector (you'd be loading 4 unrelated values that you'd then have to unpack).
- Memory layout doesn't naturally align to 16 bytes.
- Code clarity matters more than the marginal performance gain.

**Interview insight:** A candidate who suggests using `float4` for bandwidth-bound kernels shows they know the wider-load trick. Many CUDA tutorials don't cover this, so it's a senior-level signal.

### Q9. What is "L2 cache compression" and how does it help bandwidth?

**Answer:**

**L2 compression** (Ampere+, AKA "compressed L2") is a hardware feature where the GPU's L2 cache transparently compresses cache lines when they contain compressible patterns (zeros, repetitions, gradients).

**How it works:**

1. When data is fetched from HBM into L2, the L2 controller analyses the cache line for compressibility.
2. If compressible, it stores the line in a compressed format internally — possibly only 64 bytes instead of 128.
3. From the SM's perspective, accesses still see a normal 128-byte cache line; compression is transparent.
4. The benefit: more cache lines fit in L2 (effective capacity increase) and writeback to HBM uses less bandwidth.

**What gets compressed:**

- Cache lines containing all zeros → 1 byte of metadata, no payload.
- Lines with repeating patterns → small payload + metadata.
- Lines with low entropy (e.g., gradient patterns in graphics) → moderate compression.
- Random data → no compression (stored normally).

**Benefit for deep learning:**

Activations in neural networks, especially after ReLU, often have many zeros (sparsity). L2 compression detects this and effectively doubles the bandwidth and capacity for such tensors. No code changes required.

**Numerical example:**

For a kernel processing ReLU output where 50% of values are zero, L2 compression can effectively double the L2 hit rate and reduce HBM traffic by ~30%, giving ~15–20% kernel speedup transparently.

**Limitations:**

1. **Not always a win.** For incompressible data, the compression analysis is wasted work. The hardware skips compression in this case but the analysis itself has some cost.

2. **Asymmetric access patterns** can prevent compression. Random scatter writes are hard to compress on the fly.

3. **Profiling tools may report "uncompressed bytes" vs "compressed bytes"** — useful to verify compression is happening.

4. **Not enabled for all access patterns.** Some kernels disable it via launch attributes if compression hurts more than helps.

**Interview insight:** L2 compression is an obscure but real optimisation. A candidate who mentions it in the context of ReLU networks or sparse data signals they're tracking the latest hardware features.

### Q10. Describe the relationship between achieved bandwidth, occupancy, and memory-bound vs compute-bound kernels.

**Answer:**

A kernel's performance is limited by either compute throughput, memory bandwidth, or some combination. The relationship between these and occupancy is non-trivial.

**Memory-bound kernels:**

- Defined as: kernel performance limited by HBM bandwidth, not by compute.
- Profile: many memory loads/stores, simple compute per memory op.
- Example: vector add (`c = a + b`), saxpy, simple element-wise transforms.
- Optimisation focus: maximise effective bandwidth (coalescing, vectorised loads, prefetching).
- **Higher occupancy usually helps.** More resident warps = more in-flight memory requests = better HBM utilisation.

**Compute-bound kernels:**

- Defined as: kernel performance limited by ALU/tensor core throughput.
- Profile: high arithmetic intensity (ops per byte loaded).
- Example: dense matrix multiply, FFT, cryptographic kernels.
- Optimisation focus: keep functional units busy (instruction-level parallelism, register blocking).
- **Higher occupancy helps less or not at all.** Once enough warps are running to keep the units busy, more warps just contend for resources.

**The roofline model:**

A workload's max throughput is `min(peak_flops, bandwidth × arithmetic_intensity)`. The "roof" has two slopes: one rising linearly with intensity (bandwidth-bound), one flat (compute-bound). The crossover is at `peak_flops / bandwidth`.

For A100: 19.5 TFLOPs / 1550 GB/s ≈ 12 FLOPs/byte. Workloads below this intensity are memory-bound; above, compute-bound.

**Identifying which applies to your kernel:**

1. **Profile in Nsight Compute.** Look at "GPU Speed Of Light" section.
2. **Achieved memory bandwidth:** if it's 75–95% of peak, you're memory-bound.
3. **Achieved compute throughput:** if it's 75–95% of peak, you're compute-bound.
4. **Both low:** you're latency-bound — neither resource is saturated, the kernel is stalling on something else (e.g., warp synchronisation, register dependencies).

**Occupancy interaction:**

- **Memory-bound + low occupancy = bad.** Memory accesses don't overlap; bandwidth is wasted.
- **Memory-bound + high occupancy = good.** Many warps issue memory requests in parallel; bandwidth is saturated.
- **Compute-bound + low occupancy = often fine.** A few warps with high ILP can saturate compute units.
- **Compute-bound + high occupancy = often fine, possibly contention.** More warps mean more competition for SM resources, but throughput is still bounded by compute units.
- **Latency-bound + low occupancy = bad.** Need more warps to hide stalls.

**When to push for higher occupancy:**

- Memory-bound kernels with achieved bandwidth significantly below peak.
- Latency-bound kernels (Nsight Compute shows high "stall reasons").

**When occupancy doesn't help:**

- Compute-bound kernels already at >90% peak.
- Kernels where increasing occupancy forces register spills (which hurt more than the occupancy helps).

**Interview insight:** A candidate who thinks "occupancy = always good" misses nuance. A candidate who can articulate when occupancy is the bottleneck vs when it's not shows they've actually profiled and tuned CUDA kernels in production.
