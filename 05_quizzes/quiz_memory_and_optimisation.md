# Quiz — Memory and Optimisation

**Subject:** CUDA
**Topics covered:** Memory hierarchy, coalescing, occupancy, profiling, optimisation
**Format:** Multiple-choice and short-answer questions. Answers at the end.

---

### Q1. What is "memory coalescing"?

---

### Q2. A warp accesses 32 consecutive 4-byte values. How many cache lines does this touch?

---

### Q3. A warp accesses `data[tid * 8]` for 32 threads. Roughly what fraction of memory bandwidth is used?

---

### Q4. Why is array-of-structures (AoS) often slower than structure-of-arrays (SoA) on a GPU?

---

### Q5. The cache line size on modern NVIDIA GPUs is:

a) 32 bytes
b) 64 bytes
c) 128 bytes
d) 256 bytes

---

### Q6. What is a "shared memory bank conflict"?

---

### Q7. For a 32×32 shared memory matrix accessed by columns, what is the simplest fix to eliminate bank conflicts?

---

### Q8. Higher occupancy always means better performance.

a) True
b) False — and explain why

---

### Q9. Name three Nsight Compute "stall reasons" and what each indicates.

---

### Q10. What is "kernel fusion" and why does it often speed up memory-bound code?

---

### Q11. For a kernel doing 100 million single-precision multiply-adds in total, executed on an A100 (peak ~19.5 TFLOPS FP32), what's the minimum theoretical kernel time?

---

### Q12. What is the "Speed of Light" section in Nsight Compute, and what should you look for first?

---

### Q13. A kernel achieves 200 GB/s memory bandwidth on an A100 with peak HBM bandwidth ~1550 GB/s. Is this kernel memory-bound or compute-bound? Why?

---

### Q14. What is "L2 persisting" (Ampere+) and when does it help?

---

### Q15. Why is `__launch_bounds__` sometimes used, and what does it limit?

---

## Answers

**A1.** Memory coalescing is the GPU memory subsystem's ability to combine multiple thread accesses into a single transaction when threads in a warp access contiguous, naturally-aligned addresses. A coalesced warp load reads a 128-byte cache line in one transaction.

**A2.** **One** cache line. 32 × 4 = 128 bytes, exactly one cache line.

**A3.** ~12.5% (1/8). With stride 8, addresses span 8 × the original range. 32 × 4 bytes useful spread over 8 cache lines = 256 + bytes / 1024 fetched. Useful bytes / fetched bytes = 128 / 1024 ≈ 12.5%.

**A4.** AoS interleaves struct members. Threads in a warp accessing the same field (e.g., `arr[tid].x`) see addresses separated by `sizeof(struct)` bytes. The accesses span many cache lines, with most bytes in each line going to other (unused) fields. SoA stores each field in its own contiguous array, so warp access to `field_x[tid]` is fully coalesced (one cache line per warp).

**A5.** (c) 128 bytes. Matches the natural warp width of 32 threads × 4 bytes.

**A6.** A bank conflict occurs when two or more threads in the same warp access different addresses within the same bank in the same shared memory operation. The hardware serialises them — N-way conflict means N cycles instead of one. Broadcast (all threads accessing the same address) is NOT a conflict.

**A7.** Pad the array: declare `__shared__ float tile[32][33]` instead of `[32][32]`. The extra column shifts each row by one bank, so column access lands on different banks across rows. Costs ~3% extra shared memory for ~32× speedup.

**A8.** (b) False. Higher occupancy helps memory-bound kernels (more in-flight requests), but compute-bound kernels can saturate compute units at moderate occupancy. Pushing for higher occupancy can force register spills (slower) or hurt instruction-level parallelism. Volkov's classic argument shows compute-bound kernels can be optimal at 25% occupancy with high ILP.

**A9.** Several valid answers. Three examples:
- **`stall_long_scoreboard`**: waiting for a global memory load. Indicates memory-bound or insufficient latency hiding.
- **`stall_wait`**: waiting at `__syncthreads()`. Indicates imbalance — slow warps holding up fast ones.
- **`stall_dispatch_stall`**: waiting for the dispatch unit, often due to register dependency on a recent op. Indicates limited ILP within a thread.

**A10.** Kernel fusion combines multiple operations into one kernel launch. For element-wise pipelines, the intermediate results stay in registers instead of being written to global memory and read back. Memory traffic is reduced (often 3–5× for chains of element-wise ops), and on memory-bound code this directly translates to speedup. Frameworks like XLA, TorchInductor, and Triton automate fusion.

**A11.** Each multiply-add counts as 2 FLOPs (1 multiply + 1 add). 100 million FMAs = 200 million FLOPs = 2 × 10^8 FLOPs. At 19.5 × 10^12 FLOPs/sec peak, time = 2 × 10^8 / 19.5 × 10^12 = ~10^-5 sec = **10 microseconds** absolute minimum. Real kernels won't quite reach this due to memory access, kernel launch overhead, and not all SMs being utilised perfectly.

**A12.** "Speed of Light" shows utilisation as a percentage of peak on each major axis (compute, memory, L1, L2, tensor cores). Look first at memory throughput (% of peak) and compute throughput (% of peak) to determine if your kernel is memory-bound, compute-bound, or latency-bound. Whichever is highest is your binding constraint.

**A13.** Need more information to answer definitively, but 200 / 1550 = 13% bandwidth utilisation. Compute could be saturated or the kernel could be memory-bound but inefficient (uncoalesced access). Without knowing compute utilisation, can't be sure. Generally, 13% bandwidth means there's room to optimise either by feeding the kernel more data or by improving access patterns.

**A14.** L2 persisting (cudaMemAdvise + cudaStreamAttributeAccessPolicyWindow) marks a region of global memory as high-priority for L2 cache retention. The L2 will preferentially evict non-persisting data, keeping the marked region cached for reuse across kernel invocations. Helps when a hot region (e.g., attention KV cache, lookup table) is reused across many kernel calls and L2 has spare capacity.

**A15.** `__launch_bounds__(max_threads, min_blocks)` tells the compiler the launch constraints, which it uses to compute a register limit per thread. By limiting registers, the compiler can ensure higher occupancy. Limits: registers per thread (which may force spills if the kernel naturally needs more). Used when you want to guarantee a target occupancy at the cost of potentially lower per-thread performance.
