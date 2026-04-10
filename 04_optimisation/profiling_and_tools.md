# Profiling and Tools — Interview Questions

**Subject:** CUDA Optimisation
**Topic:** Nsight Compute, Nsight Systems, Metric-Based Optimisation
**Difficulty tiers:** Fundamentals / Intermediate / Advanced

---

## Fundamentals

### Q1. What is the difference between Nsight Systems and Nsight Compute?

**Answer:**

**Nsight Systems (`nsys`):**

- **System-wide timeline profiler.** Shows the activity of CPU, GPU, memory transfers, and CUDA API calls over time.
- **Identifies high-level bottlenecks:** Is the program GPU-bound or CPU-bound? Are kernels overlapping with copies? Is there idle GPU time?
- **Doesn't profile inside kernels.** It can show how long each kernel takes, but not why it took that long.
- **Use case:** Initial optimisation pass — find the slow kernels, identify overlap issues, see if streams are working.

**Nsight Compute (`ncu`):**

- **Per-kernel deep profiler.** For each kernel launch, captures detailed metrics about its execution: instruction mix, memory throughput, occupancy, stall reasons, source-level attribution.
- **Tells you why a kernel is slow.** "This kernel is bandwidth-bound, achieving 60% of peak HBM" or "This kernel has 30% bank conflicts on shared memory".
- **Use case:** Once you've identified a slow kernel via Nsight Systems, use Nsight Compute to dig in.

**The complementary workflow:**

1. **Nsight Systems first:** Find slow kernels and bad overlap.
2. **Nsight Compute second:** For each slow kernel, analyse the metrics, identify bottlenecks, fix.
3. **Repeat:** After fixes, profile again to verify improvement.

**Replacement for `nvprof`:**

`nvprof` was the older command-line profiler, deprecated. Nsight Compute and Nsight Systems are the modern replacements with much richer metrics.

### Q2. How do you start profiling a CUDA program with Nsight Systems?

**Answer:**

**Basic command:**

```bash
nsys profile -o my_profile ./my_program arg1 arg2
```

This runs `my_program` and captures a profile to `my_profile.nsys-rep`. Open with `nsys-ui my_profile.nsys-rep` for a graphical view.

**Useful flags:**

- `-t cuda,nvtx,osrt,cudnn,cublas`: trace these subsystems. NVTX traces user-defined ranges; cudnn/cublas show library kernel names.
- `-d N`: profile for N seconds, then stop (useful for long-running programs).
- `--stats=true`: print summary statistics to terminal.
- `-c cudaProfilerApi`: only profile between explicit `cudaProfilerStart`/`cudaProfilerStop` calls. Skip startup overhead.

**Example session:**

```bash
# Profile and view
nsys profile -t cuda,nvtx -o profile1 ./train.py

# Get a quick text summary
nsys stats profile1.nsys-rep
```

The text summary shows:
- Top kernels by total time.
- CUDA API call statistics.
- GPU and CPU utilisation summaries.

**What to look for:**

1. **GPU utilisation.** If <80%, the GPU is idle some of the time. Why?
2. **Kernel time vs API call time.** If API call time is much larger than kernel time, there's host overhead (driver issues, allocation, sync).
3. **Memory copy time.** If much time is spent in `cudaMemcpy`, look for opportunities to overlap with kernels.
4. **Long-running kernels.** Identify the top 5 by total time — these are the targets for deep profiling.

**NVTX ranges:**

Annotate your code with NVTX ranges to label phases on the timeline:

```cuda
#include <nvToolsExt.h>
nvtxRangePushA("Forward pass");
forward();
nvtxRangePop();
```

These show as named regions on the Nsight Systems timeline. Indispensable for navigating large programs.

**Interview insight:** A candidate who knows the basic `nsys profile` command and the NVTX trick shows real CUDA debugging experience.

### Q3. What does Nsight Compute's "GPU Speed Of Light" report show?

**Answer:**

The **GPU Speed Of Light (SOL)** section is the first thing to look at in Nsight Compute. It tells you, at a glance, how close your kernel is to the theoretical maximum on each major axis.

**What it shows:**

A bar chart with several axes, each showing utilisation as a percentage of peak:

1. **SM (Streaming Multiprocessor) utilisation:** Compute units busy. 100% means all SMs running flat-out.

2. **Memory throughput:** HBM bandwidth used. 100% means maximum HBM bandwidth saturation.

3. **L1/TEX cache throughput:** L1 cache bandwidth used.

4. **L2 cache throughput:** L2 cache bandwidth used.

5. **Tensor core utilisation:** (For tensor-core-using kernels) percent of peak tensor core throughput.

6. **DRAM throughput:** Same as memory throughput, just shown differently.

**How to interpret:**

- **Memory throughput >75%:** Memory-bound. Optimisation should focus on reducing memory traffic or improving cache hit rate.

- **SM/compute throughput >75%:** Compute-bound. Optimise the compute (use faster instructions, vectorise, use tensor cores).

- **Both <50%:** Latency-bound. Look at stall reasons in the warp state section.

- **Both close to 0%:** Something is very wrong — kernel may not be running, or huge stalls.

**Speed of Light specifically:**

The "Speed of Light" terminology means "the maximum theoretically possible". A 100% number means you've hit the hardware ceiling — you cannot do better without changing the algorithm. Most kernels are at 30–70%; getting to 80%+ requires careful tuning.

**Example interpretation:**

A vector-add kernel showing:
- Memory: 80%
- Compute: 5%
- L1: 80%

This is correctly memory-bound. The kernel is doing well — there's not much more to do for vector add. The 80% memory utilisation is close to peak; getting to 90% might require shifting to wider loads or improving alignment.

A matrix multiply kernel showing:
- Memory: 20%
- Compute (tensor cores): 90%

This is correctly compute-bound. The kernel is using tensor cores effectively; improving memory wouldn't help much.

A kernel showing:
- Memory: 10%
- Compute: 10%

Bad. Latency-bound or otherwise stalled. Investigate the warp state statistics section to find out why.

**Interview insight:** A candidate who can describe the SOL chart and what each bar means shows they've used Nsight Compute. The key insight is that the chart immediately tells you what category your kernel falls into.

---

## Intermediate

### Q4. How do you profile CUDA in a Docker container?

**Answer:**

Profiling CUDA inside Docker requires a few extra steps because the profiler tools need access to the GPU and certain device files.

**Nsight Systems in Docker:**

```bash
docker run --gpus all \
    --cap-add=SYS_ADMIN \
    --cap-add=SYS_PTRACE \
    -v $(pwd):/workspace \
    nvidia/cuda:12.0.0-devel-ubuntu22.04 \
    nsys profile -o /workspace/profile ./my_program
```

Key flags:
- `--gpus all`: pass through all GPUs.
- `--cap-add=SYS_ADMIN`: required for some profiling features.
- `--cap-add=SYS_PTRACE`: needed for system-call tracing.

**Nsight Compute in Docker:**

```bash
docker run --gpus all \
    --cap-add=SYS_ADMIN \
    -v $(pwd):/workspace \
    nvidia/cuda:12.0.0-devel-ubuntu22.04 \
    ncu --target-processes all -o /workspace/ncu_profile ./my_program
```

Note: Nsight Compute requires the CUDA driver to be configured for profiling. On modern installs, you may need to set:

```bash
echo 'options nvidia "NVreg_RestrictProfilingToAdminUsers=0"' | sudo tee /etc/modprobe.d/nvidia.conf
sudo update-initramfs -u
sudo reboot
```

This disables a kernel-level restriction that prevents non-root users from profiling. Required for Nsight Compute (and `nvprof`) in unprivileged containers.

**Production / Kubernetes:**

For profiling in production K8s clusters, the pod needs:
- `nvidia.com/gpu` resource.
- `securityContext.capabilities.add: [SYS_ADMIN, SYS_PTRACE]`.
- Possibly `privileged: true` (less ideal but easier).

**Triton Inference Server:**

The Triton container has Nsight Systems pre-installed. You can profile inference requests by attaching `nsys` to the running Triton process.

**Interview insight:** A candidate who has profiled CUDA in containerised environments knows the practical issues. Generic answers like "use nvprof" don't show this depth.

### Q5. Describe how to use NVTX to annotate code for profiling.

**Answer:**

**NVTX (NVIDIA Tools Extension)** is a small library for annotating your code with named ranges and markers that appear on profiler timelines.

**Basic usage:**

```cuda
#include <nvToolsExt.h>

void train_one_epoch() {
    nvtxRangePushA("epoch");
    
    nvtxRangePushA("forward");
    forward_pass();
    nvtxRangePop();
    
    nvtxRangePushA("backward");
    backward_pass();
    nvtxRangePop();
    
    nvtxRangePushA("optimizer step");
    optimizer_step();
    nvtxRangePop();
    
    nvtxRangePop();  // end "epoch"
}
```

In Nsight Systems, these ranges appear as named bars on the timeline, nested as you push/pop. Indispensable for navigating complex programs.

**Variants:**

- **`nvtxRangePushA(str)` / `nvtxRangePop()`**: thread-local stack of ranges. Push/pop pairs nest correctly.
- **`nvtxRangeStartA(str)` / `nvtxRangeEnd(id)`**: independent ranges (not stack-based). Useful for ranges that span function boundaries.
- **`nvtxMarkA(str)`**: instantaneous marker, no end. Useful for events.

**Coloring:**

```cuda
nvtxEventAttributes_t attr = {0};
attr.version = NVTX_VERSION;
attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
attr.colorType = NVTX_COLOR_ARGB;
attr.color = 0xFF00FF00;  // green
attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
attr.message.ascii = "my range";
nvtxRangePushEx(&attr);
// ...
nvtxRangePop();
```

Different colours help distinguish phases visually.

**C++ RAII wrapper:**

```cpp
class NVTXScope {
public:
    NVTXScope(const char *name) { nvtxRangePushA(name); }
    ~NVTXScope() { nvtxRangePop(); }
};

void my_function() {
    NVTXScope s("my_function");
    do_work();
}  // pop happens automatically at scope exit
```

This is the typical pattern in modern CUDA C++ code.

**Python NVTX:**

PyTorch and TensorFlow have NVTX integration:

```python
import torch.cuda.nvtx as nvtx

nvtx.range_push("forward")
output = model(input)
nvtx.range_pop()
```

PyTorch also has automatic NVTX annotations for layers if you set `torch.autograd.profiler.emit_nvtx`.

**Why this is essential for production profiling:**

A real ML training loop has thousands of small kernels. Without NVTX, the timeline is an undifferentiated blur. With NVTX ranges marking "forward pass", "loss", "backward pass", "optimizer step", you can immediately see which phase dominates.

**Interview insight:** A candidate who uses NVTX in their workflow shows production CUDA experience. Naming `range_push`/`range_pop` and the PyTorch integration is a strong signal.

### Q6. What are some common Nsight Compute metrics for memory analysis?

**Answer:**

**Throughput / efficiency metrics:**

1. **`dram__bytes.sum.per_second`**: actual HBM bytes per second. Compare to peak HBM bandwidth.

2. **`l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum.per_second`**: L1 cache load throughput from global memory operations.

3. **`l2_tex_read_throughput`** (legacy name) or `lts__t_bytes_op_read.sum.per_second`: L2 read throughput.

4. **`smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.ratio`**: average bytes per sector — utilisation of fetched data. Low values indicate sparse access.

5. **`smsp__sass_average_data_bytes_per_wavefront_mem_global`**: similar, but per warp.

**Coalescing metrics:**

- **`l1tex__data_pipe_lsu_wavefronts_mem_global_op_ld.sum`**: number of L1 wavefronts (transactions). Compare to the number of warp-level loads issued. A ratio of 1 means perfect coalescing; higher ratios indicate uncoalesced access.

- **`smsp__inst_executed_op_global_ld.sum`**: number of global load instructions executed.

Coalescing efficiency = `(number of loads) / (number of wavefronts)`. 1 is ideal; 8 means each warp load triggers 8 transactions.

**Cache hit rates:**

- **`l1tex__t_sector_hit_rate.pct`**: L1 cache hit rate.
- **`lts__t_sector_hit_rate.pct`**: L2 cache hit rate.

Together, they show how much of your memory traffic is being absorbed by caches vs going to HBM.

**Bank conflict metrics:**

- **`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`**: shared memory load bank conflicts.
- **`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum`**: shared memory store bank conflicts.

**Atomic operations:**

- **`l1tex__t_sectors_pipe_lsu_mem_global_op_atom.sum`**: number of L1 sectors involved in atomics.

**Sample command:**

```bash
ncu --metrics dram__bytes.sum.per_second,smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.ratio,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum ./my_program
```

This produces a focused report on the metrics you care about.

**Interview insight:** Naming specific metrics like `dram__bytes.sum.per_second` or `l1tex__data_bank_conflicts...` shows you've actually used Nsight Compute. Generic answers about "look at memory metrics" don't.

---

## Advanced

### Q7. Walk through the diagnostic process for a kernel that's running slower than expected.

**Answer:**

A systematic approach for "this kernel should be fast but isn't":

**Step 1: Establish "what is expected".**

- What's the theoretical bandwidth or compute requirement of the kernel?
- Use the roofline model: arithmetic intensity × peak bandwidth (memory-bound) or peak compute throughput (compute-bound).
- Compute the expected runtime: bytes / bandwidth or ops / FLOPs.

**Step 2: Measure actual runtime.**

```cuda
cudaEvent_t start, stop;
cudaEventCreate(&start); cudaEventCreate(&stop);
cudaEventRecord(start);
my_kernel<<<g, b>>>(args);
cudaEventRecord(stop);
cudaEventSynchronize(stop);
float ms;
cudaEventElapsedTime(&ms, start, stop);
```

Compare to expected. If actual >> expected, there's a problem.

**Step 3: Run Nsight Compute.**

```bash
ncu -o profile ./my_program
ncu-ui profile.ncu-rep
```

Open the report and check the GPU Speed of Light section.

**Step 4: Identify the binding constraint.**

- If memory utilisation is low and compute is low: latency-bound. Check stall reasons.
- If memory is high but utilisation per byte is low: uncoalesced access. Check cache line utilisation.
- If shared memory bank conflicts are high: padding or restructure.
- If compute is high: kernel may be near peak; optimisation has reached the algorithmic limit.
- If everything is low: kernel may be too small (launch overhead dominates) or fundamentally serial (low ILP).

**Step 5: Look at stall reasons.**

Warp State Statistics shows what the warps are waiting on:
- **`stall_long_scoreboard`**: memory loads. Reduce traffic, improve cache, increase ILP.
- **`stall_wait`**: barriers. Balance work, reduce sync.
- **`stall_dispatch_stall`**: register dependencies. Reduce live variable count.
- **`stall_lg_throttle`**: memory throttle. Too many in-flight ops.

**Step 6: Source-level analysis.**

In the source view, find the lines responsible for the dominant stalls. Often a single line is responsible for most of the wait.

**Step 7: Apply targeted fix.**

Based on the diagnosis:
- Bandwidth limited → coalesce, use shared memory, vector loads, prefetch.
- Compute limited → tensor cores, ILP, instruction-level optimisation.
- Latency limited → more occupancy, more ILP per thread, fewer dependencies.
- Sync limited → balance work across threads, reduce sync frequency.

**Step 8: Re-profile.**

Verify the fix actually helped. Sometimes "obvious" fixes don't help because the assumed bottleneck wasn't the real one.

**Step 9: Iterate.**

After fixing the dominant bottleneck, the next bottleneck appears. Repeat until further optimisation isn't worth the effort.

**Common gotchas:**

1. **Optimisation that hurts.** Always measure before and after. Sometimes "reasonable" changes make things worse.

2. **Comparing apples to oranges.** Make sure you're profiling the same workload, same input size, same launch config.

3. **Cold vs warm cache effects.** First few runs may differ from steady-state. Profile multiple iterations and average.

4. **Compiler differences.** Optimisation level, target architecture, and ptxas flags can change everything.

**Interview insight:** A candidate who walks through this systematic process shows real engineering discipline. Random "try things and see" suggests inexperience.

### Q8. What is the difference between a "metric" and a "counter" in Nsight Compute, and why does it matter?

**Answer:**

Nsight Compute has two related but distinct concepts:

**Counters:**

Hardware performance counters built into the GPU. Each is a raw count of some event (e.g., "number of L1 cache hits", "number of warp instructions executed"). The GPU has dozens of counters, but only a few can be sampled simultaneously per kernel run.

**Metrics:**

Higher-level computed values derived from one or more counters. For example, "L1 hit rate" is computed as `L1_hits / L1_accesses`. Nsight Compute provides hundreds of metrics, named with a hierarchical scheme.

**Why the distinction matters:**

1. **Counter contention.** Because only a few counters can be measured per kernel run, asking for metrics that depend on many counters requires multiple kernel replays. Nsight Compute reruns the kernel several times (with different counter sets) to gather all the requested metrics. This makes profiling slower for kernels with complex requirements.

2. **Metric naming.** Nsight Compute metrics have a precise hierarchical naming convention:
   ```
   <unit>__<event>.<rollup>.<submetric>
   ```
   For example, `dram__bytes.sum.per_second`:
   - Unit: `dram` (DRAM)
   - Event: `bytes`
   - Rollup: `sum` (sum across all instances)
   - Submetric: `per_second` (rate)

3. **Computing custom metrics.** You can compose your own metric expressions if you need something Nsight Compute doesn't provide directly.

**Performance impact of profiling:**

- **Single-run profiling** (default fast mode): a small set of metrics, single kernel run. Fast.
- **Full profiling**: hundreds of metrics, may require many kernel replays. Slow — sometimes 100× the kernel's actual runtime.

For production profiling on a long-running program, use `--set full` only when you need the depth. For quick checks, the default sets are sufficient.

**Sample commands:**

```bash
# Quick speed-of-light check
ncu --set basic ./my_program

# Detailed memory analysis
ncu --section MemoryWorkloadAnalysis ./my_program

# Custom metrics
ncu --metrics dram__bytes.sum.per_second,smsp__inst_executed.sum ./my_program
```

**Interview insight:** Knowing the metric naming convention and the cost of full profiling shows production-grade Nsight Compute usage. Most candidates only know "open the GUI and click around".

### Q9. What is "kernel replay" in Nsight Compute, and what are its implications?

**Answer:**

**Kernel replay** is Nsight Compute's mechanism for collecting more metrics than the GPU's counters can capture in a single run. It works by re-executing each kernel multiple times with different counter configurations.

**How it works:**

1. The kernel runs once normally.
2. Nsight Compute saves the kernel's launch arguments and any input state it can capture.
3. The kernel is then run again, with a different set of counters enabled.
4. Repeat for each set of counters needed.
5. All measurements are aggregated into a single report.

**Implications:**

**1. Massive slowdown.**

Each kernel run can be slow on its own. Multiplied by the number of replay passes (often 5–20 for full profiling), the total profiling time can be 10–100× the kernel's natural runtime.

For a kernel that normally takes 1 ms, a full Nsight Compute profile can take 10–100 ms — fine for one kernel, but for a program with thousands of kernel launches, the profiling session may take many minutes.

**2. Determinism requirement.**

For replay to work correctly, the kernel must be **deterministic** — running it twice with the same inputs must produce the same results and the same execution profile. Most kernels are deterministic, but some are not:

- Atomics with floating-point summation (associativity violations).
- Race conditions (bugs).
- External state (kernel reads from a counter that increments per call).

For non-deterministic kernels, replay produces inconsistent metrics that don't really describe a single run.

**3. Correctness concerns.**

If the kernel writes to global memory and the original output is needed by subsequent code, replay can break the program. Nsight Compute attempts to save and restore the affected memory, but this isn't always possible.

For production programs, profile a small subset of kernels (e.g., 1 in 100) rather than all of them.

**4. Workarounds:**

- **`--launch-skip`** and **`--launch-count`**: profile only specific kernel launches by index.
- **`--replay-mode application`**: replay the entire application instead of individual kernels. Slower but works for non-deterministic kernels.
- **`--kernel-id`**: profile specific kernels by name.

**5. Range profiling:**

Instead of per-kernel profiling, use **range profiling** to measure metrics across an entire region (e.g., a forward pass). Less detail, but faster and works without replay:

```bash
ncu --section SpeedOfLight --target-processes all ./my_program
```

**Interview insight:** Knowing about replay and its costs is essential for profiling real workloads. Junior CUDA users hit "ncu has been running for 20 minutes" and don't know why; senior users understand replay and choose more focused profiling.

### Q10. How do you profile a multi-GPU program?

**Answer:**

Multi-GPU profiling is more complex than single-GPU because you need to capture activity across all GPUs and correlate them.

**Nsight Systems for multi-GPU:**

```bash
nsys profile -o multi_gpu_profile --gpu-metrics-device=all ./my_program
```

`--gpu-metrics-device=all` collects metrics from every GPU. The resulting timeline shows each GPU as a separate row, with kernels and copies aligned in time.

**What to look for:**

1. **Per-GPU utilisation.** Are all GPUs busy? If one is idle while others are working, you have load imbalance.

2. **Inter-GPU communication.** NCCL ops (all-reduce, all-gather) appear on the timeline. How long do they take? Are they overlapping with compute?

3. **Cross-GPU bandwidth.** Look at NVLink utilisation (if available). Saturated NVLink may be the bottleneck on multi-GPU training.

4. **Synchronisation.** Where are the GPUs waiting on each other?

**Nsight Compute for multi-GPU:**

Nsight Compute runs per-process. For multi-GPU multi-process (e.g., MPI with one GPU per process), profile each process separately:

```bash
mpirun -n 8 ncu --target-processes all -o profile_%p ./train
```

`%p` is the PID — produces one profile file per process.

**For single-process multi-GPU (PyTorch DDP, custom):**

```bash
ncu --target-processes all -o profile ./train
```

**NCCL profiling:**

NCCL has its own profiling layer. Set `NCCL_DEBUG=INFO` to log communication operations. Set `NCCL_DEBUG=TRACE` for very detailed logs.

For performance debugging:

```bash
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL ./train
```

**MPI traces:**

For MPI-based multi-node, integrate with `mpiP` or Score-P for cross-node correlation. NVIDIA tools focus on within-node GPU activity; multi-node coordination needs additional tooling.

**Common patterns to find:**

1. **Stragglers.** One GPU is slower (different work, hardware issue, thermal throttling). All-reduce waits for the slowest.

2. **Communication-bound training.** All-reduce takes longer than compute. Solutions: gradient compression, larger batch size, better topology, hierarchical all-reduce.

3. **Imbalanced model parallelism.** One pipeline stage is slower than others. Adjust the partition.

4. **Bad NUMA placement.** GPUs access memory on the wrong NUMA node. Check `nvidia-smi topo -m`.

**Visualisation:**

Nsight Systems' timeline view is essential for multi-GPU. The horizontal alignment shows what each GPU was doing at the same wall-clock moment, making coordination issues obvious.

**Interview insight:** Multi-GPU profiling is the hard mode of CUDA performance work. A candidate who has done it knows about NCCL_DEBUG, the per-process profiling pattern, and the cross-GPU timeline view. Most CUDA users have only profiled single-GPU programs.
