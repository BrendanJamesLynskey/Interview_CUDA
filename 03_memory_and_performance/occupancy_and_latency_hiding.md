# Occupancy and Latency Hiding — Interview Questions

**Subject:** CUDA Performance
**Topic:** Occupancy, Resource Limits, Latency Hiding, Stall Reasons
**Difficulty tiers:** Fundamentals / Intermediate / Advanced

---

## Fundamentals

### Q1. What is "occupancy" in CUDA, and how is it computed?

**Answer:**

**Occupancy** is the ratio of resident warps per SM to the maximum supported by the hardware:

$$\text{Occupancy} = \frac{\text{active warps per SM}}{\text{max warps per SM}}$$

For modern GPUs (Volta+), the max is 64 warps per SM = 2048 threads per SM.

**Why it matters:**

Occupancy is the GPU's mechanism for hiding memory latency. When one warp stalls on a memory load, the warp scheduler picks a different warp to run. More resident warps = more chances to find a ready warp = better latency hiding.

If a kernel has occupancy 25% (16 warps per SM), and a load takes 400 cycles, the scheduler can issue 16 instructions before all warps are blocked. That's 16 cycles of useful work for 400 cycles of latency — most of the latency is exposed as stalls.

At 100% occupancy (64 warps), the scheduler has 64 chances per cycle to find work. Most of the 400-cycle load latency is hidden.

**What limits occupancy:**

1. **Registers per thread.** A 256 KB register file divided by 32 (registers per thread) gives 8192 threads = 256 warps. But max is 64 warps, so the register file isn't the limit unless registers per thread is high. If registers per thread = 64, the register file allows 4096 threads = 128 warps — still over the max. At 128 registers per thread, only 2048/2 = 1024 threads = 32 warps — 50% occupancy.

2. **Shared memory per block.** SM shared memory / (shmem per block) bounds blocks per SM. Multiply by (threads per block / 32) for warps per SM.

3. **Block size.** A small block size means more blocks per SM (more flexibility), but you can't exceed the max blocks per SM (32 on A100).

4. **Threads per block.** Capped at 1024.

**Computing occupancy in code:**

```cuda
int max_blocks_per_sm;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, my_kernel, block_size, shared_mem_per_block);

int active_warps = max_blocks_per_sm * (block_size / 32);
int max_warps = 64;  // for A100/H100
float occupancy = (float)active_warps / max_warps;
```

**Tools:**

- **CUDA Occupancy Calculator** (Excel sheet): historic, still useful for what-if analysis.
- **`cudaOccupancyMaxPotentialBlockSize`**: returns the block size maximising occupancy for a given kernel.
- **Nsight Compute**: reports "achieved occupancy" — what was actually achieved vs theoretical max.

### Q2. Does higher occupancy always mean better performance?

**Answer:**

**No.** Occupancy is a means, not an end. The goal is hiding latency. If your kernel doesn't need much hiding (because it's compute-bound, or has good ILP per thread), higher occupancy gives no benefit and can even hurt.

**Cases where higher occupancy doesn't help:**

1. **Compute-bound kernels.** A kernel saturating tensor cores at 50% occupancy doesn't need more warps — the limit is compute throughput. More warps just contend for the same units.

2. **Kernels with high instruction-level parallelism (ILP).** A thread that has many independent operations between memory loads can hide latency on its own (the issue queue can find independent ops). Few warps suffice.

3. **Register pressure.** Pushing for higher occupancy by reducing registers may cause spills to local memory — slow. The lost time exceeds the gained hiding.

4. **Shared memory pressure.** Smaller per-block shared memory allows more blocks but limits each block's ability to use shared memory effectively. The lost cache benefit exceeds the gain.

**Case where higher occupancy helps:**

1. **Memory-bound kernels with low ILP.** Each thread loads from global memory and does little work between loads. The only way to hide the latency is via warp switching. Higher occupancy → more switching → more hiding.

2. **Latency-bound kernels** (nothing in the SM is fully utilised, neither compute nor memory bandwidth). More warps may surface stalls that the existing warps can't.

3. **Highly divergent kernels.** Lower-occupancy kernels with divergence have fewer warps to fall back on; raising occupancy gives the scheduler more flexibility.

**The classic measurement:**

Run the same kernel at different occupancy levels (varying block size, shared memory, or `__launch_bounds__`). Measure throughput. If raising occupancy from 25% to 50% helps, push further. If 50% to 75% doesn't help, you're at the sweet spot.

**Volkov's "low occupancy" argument:**

Vasily Volkov's classic talk "Better Performance at Lower Occupancy" showed that some compute-bound kernels (matrix multiply specifically) achieve maximum throughput at 12–25% occupancy by using lots of registers per thread for ILP. The conventional "100% occupancy is best" rule is wrong for these workloads.

**Interview insight:** A candidate who knows that occupancy isn't the sole goal — and can name compute-bound kernels as a counterexample — has gone beyond CUDA cookbook knowledge.

### Q3. What is "latency hiding" and how does it differ from "instruction-level parallelism"?

**Answer:**

Both are mechanisms for keeping the SM productive in the face of stalls. They're complementary.

**Latency hiding** is when the warp scheduler picks a *different warp* to run while one warp is stalled. The hardware swaps between warps every cycle if needed; the stalled warp takes its time, and other warps make progress.

Requires: enough resident warps (occupancy).

**Instruction-level parallelism (ILP)** is when a *single thread* (or warp) has multiple independent instructions in flight at once. The SM's pipelined execution units can issue dependent ops back-to-back if their dependencies are satisfied; independent ops don't need dependencies.

Requires: enough independent work per thread (typically achieved by loop unrolling or vector loads).

**Example — ILP:**

```cuda
// Without ILP
float a = data[tid];
float b = a * 2;       // dependent on a
float c = b + 1;       // dependent on b
data[tid] = c;
```

Each instruction must wait for the previous. The thread issues at one op per ~10 cycles (memory latency dominates).

```cuda
// With ILP via unrolling
float a0 = data[tid * 4 + 0];
float a1 = data[tid * 4 + 1];
float a2 = data[tid * 4 + 2];
float a3 = data[tid * 4 + 3];
// 4 independent loads in flight
float b0 = a0 * 2;
float b1 = a1 * 2;
float b2 = a2 * 2;
float b3 = a3 * 2;
// 4 independent multiplies
data[tid * 4 + 0] = b0 + 1;
data[tid * 4 + 1] = b1 + 1;
data[tid * 4 + 2] = b2 + 1;
data[tid * 4 + 3] = b3 + 1;
```

Now the thread has 4 loads in flight simultaneously. The first dependent op only waits for one of them, not the slowest serial chain.

**Combination:**

Memory latency is hidden by the *combination* of ILP and warp count. Required warps × ILP per warp ≈ memory latency / issue rate.

For memory latency 400 cycles, issue rate 1 per cycle: need 400 outstanding loads.

- 64 warps × 1 load per warp = 64 outstanding. Not enough.
- 16 warps × 4 loads per warp (ILP) = 64. Same.
- 64 warps × 4 loads per warp = 256. Better.
- 8 warps × 8 loads per warp = 64. Same as the first.

Both axes contribute. Volkov's argument (low occupancy + high ILP) reaches the same hiding capacity as low ILP + high occupancy.

**When each is preferred:**

- **High occupancy approach:** Easier — write simple per-thread code, launch many threads. The hardware handles the rest.

- **High ILP approach:** Harder — requires unrolling, vector loads, careful scheduling. But uses fewer registers per warp (since each thread does more work, total threads is lower) and gives better cache locality (each thread reuses cached data).

**Interview insight:** Knowing that occupancy and ILP are interchangeable forms of "outstanding work" is a sign of CUDA expertise. The naive view ("more warps = always better") misses this.

---

## Intermediate

### Q4. What does Nsight Compute report as "stall reasons" and how do you interpret them?

**Answer:**

Nsight Compute attributes time spent waiting in each warp to specific reasons. The major categories:

1. **`stall_long_scoreboard`**: Waiting for a global memory or texture load to complete. The dominant stall on memory-bound kernels.

2. **`stall_short_scoreboard`**: Waiting for a shared memory operation. Happens when shared memory has bank conflicts or when the access depends on a recent register write.

3. **`stall_wait`**: Waiting at a `__syncthreads()` or similar barrier. Indicates the slowest warp is delaying the rest.

4. **`stall_dispatch_stall`**: Waiting for the dispatch unit. The instruction can't be dispatched because the issue slot is busy or the source operand isn't ready in registers.

5. **`stall_lg_throttle`**: Local/global memory throttle — too many memory transactions in flight, waiting for the queue to drain.

6. **`stall_drain`**: Waiting for the pipeline to drain at the end of a thread or before a sync.

7. **`stall_imc_miss`**: Instruction cache miss. Rare but possible on very large kernels.

8. **`stall_pipe_throttle`**: Functional unit throttle — the unit (e.g., FP64) is busy.

9. **`stall_tex_throttle`**: Texture/sampling throttle.

10. **`stall_membar`**: Waiting at a memory barrier (`__threadfence`).

**Interpretation:**

- **`stall_long_scoreboard` is high (>40%):** Memory-bound. Increase ILP, reduce memory traffic, improve cache hit rate, use shared memory.

- **`stall_wait` is high:** Imbalance at synchronisation barriers. Some threads finish much faster than others. Restructure to balance work, or use cooperative groups for finer-grained sync.

- **`stall_dispatch_stall` is high:** Register file pressure or instruction dispatch limitation. Reduce register usage, simplify expressions, or push for more ILP.

- **`stall_lg_throttle` is high:** Memory subsystem is saturated with in-flight ops. Reduce the number of outstanding loads, or batch them.

- **All stalls low:** Kernel is compute-bound or running near peak. Focus on reducing instruction count, using tensor cores, or other compute optimisations.

**Reading the report:**

Nsight Compute's "Warp State Statistics" section gives a stacked-bar view of stall reasons. Look for the dominant cause and address it specifically.

**Typical optimisation cycle:**

1. Run kernel, profile in Nsight Compute.
2. Identify top stall reason.
3. Apply targeted fix.
4. Re-profile. Verify the stall reason changed.
5. Repeat with the new dominant stall.

This is much more effective than "try things and hope".

**Interview insight:** A candidate who can name specific stall reasons and what they mean shows they've actually used Nsight Compute. Vague answers about "use the profiler" don't show this.

### Q5. Why might increasing block size from 128 to 256 hurt performance?

**Answer:**

Counterintuitive but real. Common reasons:

**1. Reduced number of resident blocks per SM.**

If the SM has 32 max blocks and a block size of 128 (4 warps), at most 32 × 4 = 128 warps would fit, but max warps is 64, so the SM holds 16 blocks of 4 warps each (the warp limit binds first).

With block size 256 (8 warps), 8 blocks fit (8 blocks × 8 warps = 64 warps). Same total occupancy.

But: with 16 small blocks vs 8 large blocks, the scheduler has more flexibility — different blocks at different points in their execution can balance. With fewer larger blocks, you might end up with all blocks at the same `__syncthreads`, causing global stalls.

**2. Larger barrier groups.**

`__syncthreads()` is a barrier across the whole block. A 256-thread block has all 256 threads waiting. A 128-thread block has 128. Latency-wise the barrier itself is similar, but the variance in arrival is more pronounced with more threads.

**3. Reduced shared memory per block (if shared memory is the limit).**

If you have 96 KB shared memory per SM and your kernel uses 12 KB per block, you fit 8 blocks. With 256-thread blocks that's 2048 threads total. With 128-thread blocks — but the same 12 KB shared memory per block — you also fit 8 blocks but only 1024 threads. So 128-thread blocks would actually have lower occupancy here.

The interaction is complex; sometimes smaller blocks are better, sometimes larger, depending on the specific resource constraints.

**4. Synchronisation overhead.**

A 256-thread block does 8 warps' worth of work between syncs. A 128-thread block does 4 warps' worth. The overhead per sync is constant; smaller blocks pay more often per unit of work.

**5. Register usage interactions.**

Block size doesn't directly change registers per thread, but the combination of block size and register count determines blocks per SM. A 256-thread block using 64 registers per thread requires 16384 registers — fits 4 blocks per SM in 65536. A 128-thread block at the same register count fits 8 blocks. The 128-thread version achieves higher occupancy.

**Conclusion:**

Block size is tightly coupled to the kernel's resource usage. The "right" block size varies. Use `cudaOccupancyMaxPotentialBlockSize` to ask the runtime for the optimum, then verify empirically.

**Interview insight:** A candidate who sticks with "256 is always best" misses the nuance. The right answer is "it depends — and here's how to measure".

### Q6. What is `__launch_bounds__` and how is it used?

**Answer:**

`__launch_bounds__(max_threads_per_block, min_blocks_per_multiprocessor)` is a kernel attribute that tells the compiler the launch configuration constraints. The compiler uses this to optimise register allocation.

**Syntax:**

```cuda
__global__ void __launch_bounds__(256, 4) my_kernel(args) {
    // ...
}
```

Tells the compiler:
- Block size will be at most 256 threads.
- We want at least 4 blocks resident per SM.

**Effect:**

Given these constraints, the compiler computes the maximum allowed registers per thread:

`max_registers = total_register_file_size / (max_threads_per_block × min_blocks_per_multiprocessor)`

For 65536 registers, 256 threads/block, 4 blocks/SM:
`65536 / (256 × 4) = 64 registers/thread`

The compiler then targets 64 or fewer registers per thread, possibly spilling to local memory if the kernel naturally needs more.

**When to use:**

1. **You want guaranteed occupancy.** Default compilation might choose more registers per thread to avoid spills, dropping occupancy. `__launch_bounds__` forces lower register usage to hit a target occupancy.

2. **You're tuning for a specific GPU.** Different GPUs have different register file sizes. Set `__launch_bounds__` to match the target.

3. **You're investigating performance.** Try different `__launch_bounds__` values to find the occupancy sweet spot.

**When not to use:**

1. **Letting the compiler decide.** Sometimes the compiler's default choices are best. Don't add launch bounds without measuring.

2. **Spilling kills performance.** If `__launch_bounds__` forces register spills, the kernel may be slower despite higher occupancy. Profile to verify.

**Compiler interaction:**

You can also limit registers via compiler flag `--maxrregcount=N` (file-level) or function attribute `__launch_bounds__` (kernel-level). The kernel attribute is preferred because it's per-kernel and self-documenting.

**Verifying the effect:**

```bash
nvcc --ptxas-options=-v my_kernel.cu
```

The output shows registers per thread for each kernel. Compare with and without `__launch_bounds__` to verify.

**Interview insight:** Knowing about `__launch_bounds__` and when to use it shows hands-on tuning experience. Candidates who only know about block size haven't gone deep enough.

---

## Advanced

### Q7. How do you reason about optimal occupancy for a given kernel?

**Answer:**

There's no universal "right" occupancy. The optimum depends on the kernel's behaviour. Reasoning principles:

**Step 1: Determine if the kernel is memory-bound, compute-bound, or latency-bound.**

Profile in Nsight Compute. Look at "GPU Speed Of Light":
- HBM utilisation > 75% → memory-bound.
- Tensor/FP throughput > 75% → compute-bound.
- Both low → latency-bound.

**Step 2: For memory-bound, push for higher occupancy.**

Memory bandwidth is best utilised with many in-flight requests. More warps = more requests in flight. Increase occupancy until either:
- Bandwidth is saturated (>90% of peak), or
- Register/shared memory pressure forces a different trade-off.

**Step 3: For compute-bound, occupancy may be moderate.**

A few warps with high ILP can saturate compute units. Increasing occupancy past the saturation point doesn't help. Find the minimum occupancy that keeps compute saturated.

**Step 4: For latency-bound, identify the stall and fix it.**

Higher occupancy might help (more warps to switch between), but the underlying stall reason (long-scoreboard, dispatch, etc.) might need addressing directly.

**Step 5: Empirical sweep.**

Compile the kernel with several `__launch_bounds__` settings, run each, measure throughput. The fastest is the answer for your specific workload.

**Tools:**

- `nvcc --ptxas-options=-v` to see register usage per kernel.
- `cudaOccupancyMaxPotentialBlockSize` to get the recommended block size.
- Nsight Compute's "Achieved Occupancy" metric to verify what you actually got.

**Common mistakes:**

1. **Optimising for theoretical occupancy.** What matters is achieved throughput, not the occupancy number itself.

2. **Always pushing for 100%.** Some kernels run faster at 50% with fewer registers. Profile.

3. **Ignoring per-warp efficiency.** A warp at 50% divergence is half as productive even at 100% occupancy. Fix divergence first.

4. **Not measuring.** Reasoning from first principles is good; measuring is better. Always run your hypothesis.

**Real-world example:**

A common optimisation for matrix multiply: use 256 threads per block, allocate 64 registers per thread (for ILP and tile registers), and accept ~25% occupancy. Performance is 2× higher than the "100% occupancy with fewer registers" version because the ILP gain dominates.

This is exactly Volkov's "low occupancy is fine for compute-bound kernels" thesis from his 2010 paper.

**Interview insight:** Reasoning carefully about occupancy — including knowing when low occupancy is correct — distinguishes senior CUDA engineers from beginners.

### Q8. What is "spilling" and how do you detect and avoid it?

**Answer:**

**Register spilling** is when the compiler can't keep all of a thread's live variables in registers and stores some in **local memory** (which is actually global memory — slow!). Each spilled variable becomes a global memory access on every use.

**Why it happens:**

- The kernel has too many live variables simultaneously (deep expressions, many arrays).
- The compiler is constrained by `__launch_bounds__` or `--maxrregcount`.
- The user explicitly requested a register limit.

**Detection:**

```bash
nvcc --ptxas-options=-v my_kernel.cu
```

Output shows:
```
ptxas info    : Compiling entry function '_Z9my_kernelPfPKfi' for 'sm_80'
ptxas info    : Function properties for _Z9my_kernelPfPKfi
    8 bytes stack frame, 12 bytes spill stores, 12 bytes spill loads
ptxas info    : Used 64 registers, 384 bytes cmem[0]
```

**`spill stores`** and **`spill loads`** indicate spilling. Any non-zero value means some variables are going through local memory. The size in bytes is roughly the worst-case spill, not the per-iteration cost.

**Performance impact:**

Each spill load is a global memory access — typically 30+ cycles minimum (L1 hit), up to 400+ cycles (HBM hit). A kernel with even modest spilling can be 2–10× slower than expected.

**Avoidance:**

1. **Reduce live variable count.**
   - Use temporary variables more sparingly.
   - Recompute values instead of caching them in registers.
   - Restructure expressions to free up registers earlier.

2. **Reduce array size when arrays are register-resident.**
   - A `float arr[16]` in registers requires 16 register slots. Smaller arrays spill less.

3. **Use shared memory instead of large per-thread arrays.**
   - A `float arr[16]` per thread × 256 threads = 4 KB. Move to shared memory; thread accesses `shared_arr[threadIdx.x * 16 + i]`.

4. **Loosen `__launch_bounds__` if you set it.**
   - If `__launch_bounds__(256, 8)` forces 32 registers and causes spills, try `__launch_bounds__(256, 4)` for 64 registers — possibly faster despite lower occupancy.

5. **Split the kernel.**
   - If the kernel has two distinct phases each with their own register pressure, splitting them reduces the live set in each.

**`#pragma unroll` interaction:**

Loop unrolling increases register pressure (more live variables in flight). If a tight loop is unrolled aggressively, it might spill. Use `#pragma unroll N` to limit unrolling, or let the compiler choose.

**Interview insight:** A candidate who knows that "spill stores: N" in ptxas output is a red flag — and can describe how to fix it — has done real CUDA performance tuning.

### Q9. Describe the relationship between the "issue rate" and the warp scheduler.

**Answer:**

Each SM has 4 warp schedulers (on Volta+). Each scheduler can issue **one instruction per cycle** to its assigned warps. So the SM's peak issue rate is **4 warps issuing per cycle = 4 instructions per cycle**.

**Meeting the issue rate:**

For each scheduler to find a ready warp every cycle, the SM must have enough warps in various states:
- Some are executing.
- Some are stalled on memory.
- Some are stalled on dependencies.
- Some are ready and waiting for an issue slot.

The scheduler picks one ready warp per cycle. If no warp is ready (rare), the slot is wasted.

**Issue rate per warp:**

Within a single warp, the maximum issue rate is one instruction per cycle (a warp runs all 32 threads in lockstep on one scheduler). So 4 schedulers × 1 warp each per cycle = 4 warps per cycle = 128 thread-instructions per cycle.

**Comparison to compute throughput:**

Each instruction has a "throughput" (how often a new instance can issue). For example:
- FMA: 1 per cycle per scheduler (full-rate).
- FP64: 1 per 2 cycles (half-rate on consumer GPUs).
- Tensor core ops: 1 per 4 cycles per scheduler (because each tensor op is a wider operation).

The kernel's effective throughput is limited by the slowest issue rate.

**Achieving 100% issue rate:**

For the SM's issue slots to be fully utilised:

1. **Enough warps** to keep all schedulers busy.
2. **Warps must be able to issue** (no stalls).
3. **Functional units must be available** (not throttled).

A kernel with low ILP and memory-bound stalls can have idle schedulers most of the time despite high theoretical occupancy.

**Profiling:**

Nsight Compute's "Compute Workload Analysis" section reports "issue slot utilisation" — the fraction of issue slots that issued an instruction. 100% means perfect saturation; lower means schedulers were idle.

**Why this matters:**

A kernel can have 100% occupancy but 50% issue slot utilisation if memory stalls dominate. The fix isn't more warps — it's reducing memory traffic or improving cache hit rate.

**Interview insight:** Knowing that occupancy and issue rate are different metrics — and that you can be high in one and low in the other — shows nuanced understanding of GPU performance. Many candidates conflate "high occupancy" with "good performance".

### Q10. What is "Volkov's hypothesis" about occupancy, and is it still relevant?

**Answer:**

**Volkov's hypothesis** (Vasily Volkov, 2010, "Better Performance at Lower Occupancy"): For compute-bound kernels with sufficient instruction-level parallelism, low occupancy can be optimal because the alternative — high occupancy with fewer registers per thread — sacrifices ILP and is slower despite the higher warp count.

**The argument:**

Latency hiding requires (warps × ILP) of outstanding work, where ILP is independent operations per warp. With high ILP per warp (say, 8 independent ops), you only need 8 warps to maintain enough outstanding work — that's ~12% occupancy on a 64-warp SM.

Each thread can use 32 × (8) = 256 registers for those 8 ops. But the SM has 65536 registers; 256 registers per thread means 256 threads = 8 warps per SM.

The math works: 8 warps × 256 registers per thread × 32 threads per warp = 65536 registers — exactly the SM register file.

So the kernel uses **all** registers and achieves low occupancy by design. High ILP with many register-resident temporaries is the trade-off.

**The benchmark Volkov used:**

Matrix multiply on Fermi. He showed that hand-tuned kernels with high ILP (each thread computes many output elements) achieved peak compute at low occupancy, whereas the conventional wisdom (high occupancy) gave only 50% of peak.

**Is it still relevant in 2024?**

Mostly **yes**, with some nuance:

1. **For compute-bound kernels, ILP is still critical.** Modern matrix multiply kernels (CUTLASS, cuBLAS) use deep register tiles and operate at moderate occupancy.

2. **For memory-bound kernels, high occupancy is still preferred.** Volkov's argument doesn't apply.

3. **Modern hardware has bigger register files.** Volta and later have 65536 registers per SM (vs Fermi's 32768). This allows more registers per thread without dropping occupancy as much.

4. **Tensor cores changed the calculus.** Tensor core kernels often achieve peak with relatively few warps because each tensor core op processes a 16×16 matrix tile per warp — high natural ILP.

5. **Modern compilers do better register allocation.** Less manual tuning is required to achieve good ILP.

**Lasting lesson:**

Don't blindly maximise occupancy. The right metric is throughput, not occupancy. For compute-bound kernels, prefer ILP over occupancy. For memory-bound, the opposite.

**Interview insight:** Knowing Volkov's name and the principle is a strong senior signal. It distinguishes CUDA experts from CUDA tutorial readers — the tutorial says "more occupancy = better"; Volkov showed that's wrong for important cases.
