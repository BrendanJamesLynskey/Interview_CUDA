# Quiz — GPU Architecture and CUDA Programming Model

**Subject:** CUDA
**Topics covered:** SMs, warps, memory spaces, kernel launches, synchronisation
**Format:** Multiple-choice and short-answer questions. Answers at the end.

---

### Q1. How many threads are in a warp on modern NVIDIA GPUs?

a) 16
b) 32
c) 64
d) Configurable

---

### Q2. What does SIMT stand for, and how does it differ from SIMD?

---

### Q3. Maximum threads per block on most modern GPUs is:

a) 256
b) 512
c) 1024
d) 2048

---

### Q4. Which of the following memory spaces is NOT cached on modern GPUs?

a) Global memory
b) Constant memory
c) Texture memory
d) Local memory (none of these — local memory is cached)

---

### Q5. A warp executing a divergent if-else where 16 threads take each branch will run at what fraction of full speed?

---

### Q6. What is the difference between `__syncthreads()` and `__syncwarp(mask)`?

---

### Q7. Which is true about tensor cores?

a) They replace the need for CUDA cores entirely.
b) They accelerate small matrix multiply-accumulate operations.
c) They only work with INT8 data.
d) They are programmable like SMs.

---

### Q8. What does occupancy measure?

---

### Q9. A block of 256 threads using 32 registers per thread on an SM with 65536 registers and max 64 warps. What is the theoretical occupancy limit?

---

### Q10. Why is shared memory faster than global memory?

---

### Q11. What does `__restrict__` do in CUDA, and when does it help?

---

### Q12. The "Independent Thread Scheduling" feature introduced in Volta:

a) Lets each thread have its own program counter, removing some divergence pitfalls.
b) Schedules threads independently across different SMs.
c) Reduces the need for __syncthreads.
d) Doubles tensor core throughput.

---

## Answers

**A1.** (b) 32. Has been 32 since the original G80 (2006).

**A2.** SIMT (Single Instruction, Multiple Threads): one instruction is issued to a warp of threads, each operating on its own registers and data. SIMD (Single Instruction, Multiple Data): one instruction operates on multiple lanes within a wide register, controlled by a single thread. SIMT is essentially SIMD with a thread-level programming abstraction on top, providing automatic coalescing and predication for divergence.

**A3.** (c) 1024. This has been the limit on most NVIDIA GPUs since Fermi.

**A4.** (a, with caveats). Global memory is cached on Fermi and later via L1 and L2. The trick answer is that ALL these spaces are cached on modern GPUs — local memory is in HBM but is cached. So none of the listed are uncached. (The question is testing whether you know "local" memory is just global memory in disguise.)

**A5.** ~50% (1/2). With 16 threads taking each branch, the warp executes both branches serially, with only 16 threads active at a time. Total time is path A + path B; useful work is at most one path's worth. Effective throughput is half.

**A6.** `__syncthreads()` synchronises all threads in a block — block-wide barrier. `__syncwarp(mask)` synchronises only the threads in the current warp matching the mask. The latter is post-Volta and explicit, since Volta's independent thread scheduling means warps are no longer implicitly lockstep. Use `__syncwarp` for warp-internal synchronisation; `__syncthreads` for block-wide.

**A7.** (b). Tensor cores are specialised units for small matrix multiply-accumulate (D = A × B + C) on small tiles. They coexist with CUDA cores on each SM. They support FP16, BF16, TF32, FP8, INT8, FP4 (depending on generation).

**A8.** Occupancy = (active warps per SM) / (max warps per SM). On A100/H100 the max is 64. Occupancy measures how full the SM's warp slots are; higher occupancy gives more opportunities for the warp scheduler to hide memory latency.

**A9.** Registers: 256 × 32 = 8192 per block. SM has 65536 registers, so 65536 / 8192 = 8 blocks per SM. Each block is 256 threads = 8 warps. 8 × 8 = 64 warps = 100% occupancy. Limited by warp count, not registers.

**A10.** Shared memory is on-chip SRAM directly accessible by SM threads, with banked parallel access (32 banks). Latency is ~30 cycles vs ~400 for HBM. Shared memory has no coherence overhead, no TLB lookup, and can serve all 32 threads of a warp from different banks in one cycle.

**A11.** `__restrict__` tells the compiler that a pointer doesn't alias other pointers — no two `__restrict__`-qualified pointers point to overlapping memory. This lets the compiler optimise more aggressively, especially around register reuse and memory ordering. Often improves performance by 5–15% on memory-intensive kernels with const-qualified inputs.

**A12.** (a). Independent thread scheduling gives each thread its own program counter, allowing the warp to handle certain divergent patterns (e.g., locks, fine-grained synchronisation) that would deadlock pre-Volta. It does not change the SIMT cost of divergence — divergent branches still execute serially.
