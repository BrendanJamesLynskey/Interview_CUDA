# Streams and Concurrency — Interview Questions

**Subject:** CUDA Optimisation
**Topic:** CUDA Streams, Events, Overlap, Multi-GPU
**Difficulty tiers:** Fundamentals / Intermediate / Advanced

---

## Fundamentals

### Q1. What is a CUDA stream and why does it exist?

**Answer:**

A **CUDA stream** is a sequence of operations (kernels, memory copies, events) that execute in order. Operations on **different streams** are independent and can run concurrently if the hardware allows.

**Why streams exist:**

Without streams, all CUDA operations would be sequential — one kernel finishes before the next starts, copies serialise with kernels, etc. Streams enable concurrent execution patterns:

1. **Overlap computation and memory transfers.** Copy chunk N+1 to GPU while computing chunk N.
2. **Multiple independent kernels concurrently.** If two kernels don't share data and the GPU has spare resources, run them at the same time.
3. **Pipeline parallelism.** Stage 1 of a pipeline runs in stream A while stage 2 runs in stream B on the previous batch.

**Default stream:**

If you don't specify a stream, operations use the default stream (stream 0, also called the NULL stream). The default stream has special semantics: it implicitly synchronises with all other streams. Anything in the default stream waits for all other streams to finish before starting, and other streams wait for the default stream to finish.

This means **mixing the default stream with explicit streams defeats concurrency**. For real concurrent code, always use explicit streams.

**Per-thread default stream (CUDA 7+):**

Compile with `--default-stream per-thread` to give each host thread its own default stream. Different host threads then have isolated default streams that don't synchronise with each other.

**Creation:**

```cuda
cudaStream_t s;
cudaStreamCreate(&s);

kernel<<<g, b, 0, s>>>(args);
cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToHost, s);

cudaStreamSynchronize(s);  // wait for stream s
cudaStreamDestroy(s);
```

### Q2. Show a simple example of overlapping kernel execution and memory transfer using streams.

**Answer:**

Classic pipeline pattern:

```cuda
const int N_CHUNKS = 4;
cudaStream_t streams[N_CHUNKS];
for (int i = 0; i < N_CHUNKS; i++) {
    cudaStreamCreate(&streams[i]);
}

float *h_in, *h_out;          // pinned host memory
float *d_in[N_CHUNKS], *d_out[N_CHUNKS];

cudaHostAlloc(&h_in, total_size, cudaHostAllocDefault);
cudaHostAlloc(&h_out, total_size, cudaHostAllocDefault);
for (int i = 0; i < N_CHUNKS; i++) {
    cudaMalloc(&d_in[i], chunk_size);
    cudaMalloc(&d_out[i], chunk_size);
}

// Pipeline: H2D copy, compute, D2H copy
for (int i = 0; i < N_CHUNKS; i++) {
    cudaStream_t s = streams[i];
    cudaMemcpyAsync(d_in[i], h_in + i * chunk_floats,
                    chunk_size, cudaMemcpyHostToDevice, s);
    process_kernel<<<g, b, 0, s>>>(d_in[i], d_out[i]);
    cudaMemcpyAsync(h_out + i * chunk_floats, d_out[i],
                    chunk_size, cudaMemcpyDeviceToHost, s);
}

// Wait for all streams to finish
cudaDeviceSynchronize();
```

**What happens at runtime (in steady state):**

| Time | Stream 0 | Stream 1 | Stream 2 |
|---|---|---|---|
| t=0 | H2D | — | — |
| t=1 | Compute | H2D | — |
| t=2 | D2H | Compute | H2D |
| t=3 | — | D2H | Compute |
| t=4 | — | — | D2H |

Three operations happen simultaneously in each "slot" — different streams overlap. Total time is roughly `(N+2) × chunk_time` instead of `N × 3 × chunk_time` for the serial version. **~3× speedup** for a 3-stage pipeline.

**Requirements for overlap:**

1. **Pinned host memory.** Pageable memory forces sync; pinned memory enables true async copies.
2. **Multiple copy engines.** Some GPUs have separate H2D and D2H engines, allowing them to run simultaneously.
3. **Independent streams.** Operations on different streams are independent.
4. **Sufficient GPU resources.** SMs and memory bandwidth must accommodate concurrent kernels.

**Verification:**

Run Nsight Systems and look at the timeline. You should see overlapping kernels and copies on different streams. If they're staircased (sequential), something is wrong — most often, pageable memory or default-stream interference.

**Interview insight:** Being able to write this pipeline pattern from memory is a basic CUDA skill expected for any GPU programming role.

### Q3. What is a CUDA event and how is it used?

**Answer:**

A **CUDA event** is a marker in a stream — a recordable point that other streams can wait on, or that can be queried for completion or used to measure time.

**Basic uses:**

1. **Timing.** Record an event before and after a kernel; subtract the times.

```cuda
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start, stream);
my_kernel<<<g, b, 0, stream>>>(args);
cudaEventRecord(stop, stream);
cudaEventSynchronize(stop);

float ms;
cudaEventElapsedTime(&ms, start, stop);
```

The advantage over CPU timing: events measure GPU time directly, including any time the kernel waited for previous work. CPU `chrono` timing measures wall-clock.

2. **Cross-stream dependencies.** Make stream B wait for an event recorded in stream A.

```cuda
cudaEventRecord(event, streamA);   // record after some work in A
cudaStreamWaitEvent(streamB, event, 0);   // streamB waits for the event
kernel<<<g, b, 0, streamB>>>(args);   // runs after the event
```

This lets you build dependency graphs across streams without using `cudaDeviceSynchronize` (which would wait for everything).

3. **Polling for completion.**

```cuda
cudaEventRecord(event, stream);
// ... do other work ...
if (cudaEventQuery(event) == cudaSuccess) {
    // event has fired; the kernel is done
}
```

**Event flags:**

- **`cudaEventDefault`**: standard, allows timing.
- **`cudaEventBlockingSync`**: `cudaEventSynchronize` blocks the calling thread (instead of busy-waiting). Better for low-power use cases.
- **`cudaEventDisableTiming`**: don't track timing — slightly faster, useful for events used only for sync.

**Common patterns:**

1. **Pipeline barriers.** Use events to synchronise pipeline stages across streams.

2. **Producer-consumer signalling.** Producer records event when data is ready; consumer waits for it.

3. **Profiling individual phases.** Record events around each phase for fine-grained timing.

**Interview insight:** A candidate who uses CUDA events for timing instead of CPU timing shows they understand the asynchronous execution model. Many beginners measure with CPU timers and get inflated numbers.

---

## Intermediate

### Q4. What is "concurrent kernel execution" and what limits it?

**Answer:**

**Concurrent kernel execution** is the ability of the GPU to run multiple kernels on different streams simultaneously, sharing the SMs.

**How it works:**

1. Two kernels are launched on different streams.
2. Each kernel is composed of blocks. Blocks are scheduled to SMs as they become available.
3. If the first kernel doesn't fill all SMs (or if its blocks vacate SMs over time), the second kernel's blocks fill the remaining SMs.
4. Both kernels execute in parallel, each using a portion of the GPU.

**Required conditions:**

1. **Different streams.** Same-stream kernels are serialised.
2. **SM availability.** If the first kernel uses all SMs, the second one waits.
3. **Resource availability.** Per-SM resources (registers, shared memory) must accommodate both kernels' block requirements.
4. **No implicit dependencies.** No event dependencies, no shared global memory contention with synchronisation.

**Why concurrent kernels often don't happen:**

1. **First kernel is large enough to fill all SMs.** Modern GPUs have many SMs (108+ on A100, 132+ on H100). If your first kernel launches enough blocks to fill them all, the second kernel waits until the first has freed up SMs — which is essentially serial.

2. **Default stream interference.** Mixing default-stream and explicit-stream operations breaks concurrency.

3. **The launch dispatcher serialises issuance.** Even with separate streams, the host-side launch dispatcher runs each launch one at a time. The GPU can run them concurrently once they're issued, but the issue path is serial.

**When concurrent kernels are useful:**

1. **Many small kernels.** Each one uses only a few SMs. Concurrency lets several run in parallel.

2. **Multi-GPU (with one stream per GPU).** Each GPU runs its own work; concurrency is across GPUs, not within one.

3. **Mixed workloads.** A small latency-critical kernel can run alongside a large background kernel without waiting.

**Real-world note:** Concurrent kernel execution sounds cooler than it is in practice. For most workloads, the bottleneck is one large kernel saturating the GPU. Concurrent kernels mostly matter for inference servers running many small queries.

**MIG (Multi-Instance GPU)** is a stronger form of concurrency — physical GPU partitioning where each instance runs independently. See `02_programming_model/host_device_interaction.md`.

**Interview insight:** A candidate who understands when concurrent kernels help (small kernels, low-utilisation per kernel) and when they don't (one big kernel) shows nuanced understanding. Many candidates assume "more streams = more parallelism" without realising the SM-saturation constraint.

### Q5. What is `cudaStreamWaitEvent` and how does it differ from `cudaStreamSynchronize`?

**Answer:**

Both involve waiting, but at very different scopes.

**`cudaStreamSynchronize(stream)`:**

- Blocks the **host thread** until all operations queued on `stream` have completed.
- The host pauses until the GPU finishes that stream's work.
- Used when the host needs to access the result of GPU work.

**`cudaStreamWaitEvent(stream, event, 0)`:**

- Inserts a wait into `stream` itself. The next operation in `stream` will not start until `event` has been signalled.
- The **host doesn't block** — it just enqueues the wait and continues issuing work.
- Used for cross-stream dependencies.

**Example to illustrate the difference:**

```cuda
cudaStream_t s1, s2;
cudaEvent_t event;

// Stream 1 does work, then signals an event
kernel_a<<<g, b, 0, s1>>>(args);
cudaEventRecord(event, s1);

// Approach 1: cudaStreamSynchronize — host waits
cudaStreamSynchronize(s1);   // host blocks until kernel_a is done
kernel_b<<<g, b, 0, s2>>>(args);   // launched after host wakes up

// Approach 2: cudaStreamWaitEvent — no host wait
cudaStreamWaitEvent(s2, event, 0);   // s2 waits for event, but host doesn't block
kernel_b<<<g, b, 0, s2>>>(args);   // launched immediately, but won't run until event fires
```

In approach 1, the host blocks. In approach 2, the host immediately moves on to do other work (launch more kernels, etc.) while s2 waits for s1.

**Why approach 2 is better for performance:**

- Host stays busy issuing more work to other streams.
- The dependency is enforced on the GPU, not via host-device round-trip.
- GPU never waits unnecessarily — as soon as the event fires, s2 begins.

**Use cases:**

1. **Pipelining.** Multiple stages on different streams, with dependencies between them. `cudaStreamWaitEvent` lets you build the dependency graph without host waits.

2. **Multi-GPU coordination.** GPU A finishes some work, signals an event. GPU B's stream waits for that event before starting its work.

3. **Host-overlapped pipelines.** Host issues work to many streams in advance, with `cudaStreamWaitEvent` enforcing the order.

**Interview insight:** Knowing `cudaStreamWaitEvent` and using it instead of `cudaStreamSynchronize` for cross-stream dependencies shows production-grade CUDA design. Many beginners over-use sync.

### Q6. What is the "Hyper-Q" feature, and what does it enable?

**Answer:**

**Hyper-Q** (Kepler+) is the hardware feature that allows multiple CPU threads — or multiple CUDA streams — to issue work to the GPU concurrently. The GPU has multiple hardware queues, each accepting independent work.

**Pre-Hyper-Q:**

The GPU had a single hardware queue. All CUDA streams were multiplexed onto this single queue, with the CUDA driver serialising access. Multiple host threads issuing CUDA calls would contend on the driver's queue, defeating the parallelism.

**Hyper-Q:**

Adds 32 hardware work queues. Each can independently dispatch kernels to SMs. Multiple streams (up to 32) can be in flight simultaneously without driver-level serialisation.

**Benefits:**

1. **True multi-stream concurrency.** Many small kernels from different streams can run truly in parallel.

2. **Multi-process MPI integration.** When several MPI processes share a GPU (e.g., via CUDA MPS — Multi-Process Service), each process gets its own queue and they don't contend.

3. **Better utilisation for diverse workloads.** A workload with many small kernels can saturate the GPU via Hyper-Q parallelism, where it would be sequential without it.

**Limit:** 32 queues. Beyond 32 streams, additional streams are multiplexed onto existing queues.

**MPS (Multi-Process Service):**

CUDA MPS is a server process that arbitrates GPU access for multiple client processes. Without MPS, each process gets its own context — and only one context can be active at a time, defeating Hyper-Q across processes. With MPS, all client processes share a single context, and Hyper-Q works for them.

```bash
# Start MPS server
nvidia-cuda-mps-control -d

# Run client processes — they automatically use MPS
./mpi_program
```

**Use case:** Multi-process inference servers, where many CPU processes each handle a subset of requests but share the GPU.

**Modern relevance:**

Hyper-Q was a big deal on Kepler/Maxwell. On modern GPUs, single kernels usually saturate SMs, so multi-stream concurrency matters less. But for specific workloads (small kernels, many tenants), Hyper-Q remains essential.

**Interview insight:** A candidate who knows Hyper-Q and MPS understands the multi-tenant GPU sharing story. Most CUDA tutorials don't cover this; it's a senior signal.

---

## Advanced

### Q7. How do you implement a producer-consumer pattern across two CUDA streams?

**Answer:**

Producer-consumer between streams uses events to signal when data is ready.

**Basic pattern:**

```cuda
cudaStream_t producer_stream, consumer_stream;
cudaEvent_t data_ready;
cudaEventCreate(&data_ready, cudaEventDisableTiming);

cudaStreamCreate(&producer_stream);
cudaStreamCreate(&consumer_stream);

float *buffer;
cudaMalloc(&buffer, size);

// Producer: write to buffer, signal event
producer_kernel<<<g, b, 0, producer_stream>>>(buffer);
cudaEventRecord(data_ready, producer_stream);

// Consumer: wait for event, then read buffer
cudaStreamWaitEvent(consumer_stream, data_ready, 0);
consumer_kernel<<<g, b, 0, consumer_stream>>>(buffer);
```

The consumer doesn't run until the producer has signalled. The host doesn't wait — both kernels are issued asynchronously.

**Pipelined producer-consumer (multiple iterations):**

```cuda
const int N = 100;
cudaStream_t s_prod, s_cons;
cudaEvent_t events[N];
cudaStreamCreate(&s_prod);
cudaStreamCreate(&s_cons);
for (int i = 0; i < N; i++) cudaEventCreate(&events[i], cudaEventDisableTiming);

for (int i = 0; i < N; i++) {
    producer_kernel<<<g, b, 0, s_prod>>>(buffer[i]);
    cudaEventRecord(events[i], s_prod);
    
    cudaStreamWaitEvent(s_cons, events[i], 0);
    consumer_kernel<<<g, b, 0, s_cons>>>(buffer[i]);
}

cudaStreamSynchronize(s_cons);
```

For each iteration:
- Producer writes to its buffer slot.
- Records an event.
- Consumer waits for that specific event before consuming the slot.

The producer and consumer run in parallel — producer can be working on iteration N+2 while consumer is still on N. This is a classic pipeline parallelism pattern.

**Buffer management:**

You need enough buffers to hold the in-flight data. With double-buffering (2 buffers, alternating), the producer can be one step ahead of the consumer. With deeper buffers, more parallelism but more memory.

**Common use cases:**

1. **Inference with overlapped pre/post processing.** Pre-process kernel produces input; main kernel consumes; post-process kernel produces output.

2. **Multi-GPU pipeline.** GPU A produces, GPU B consumes via peer access.

3. **Iterative algorithms.** One iteration produces the next iteration's input.

**Interview insight:** A candidate who can write this pattern from memory shows real CUDA programming experience. The use of `cudaEventDisableTiming` for event efficiency is a fine-grained signal of expertise.

### Q8. What is the cost of creating and destroying CUDA streams, and where should they live?

**Answer:**

**`cudaStreamCreate`** is moderately expensive — it involves allocating internal driver state and may trigger a context switch. Typical cost: **tens of microseconds**.

**`cudaStreamDestroy`** has similar cost.

For tight inner loops that need many streams, this is too expensive. The right pattern: **create streams once at startup, reuse them throughout the program's lifetime**.

**Bad pattern (don't do this):**

```cuda
for (int i = 0; i < N; i++) {
    cudaStream_t s;
    cudaStreamCreate(&s);
    kernel<<<g, b, 0, s>>>(args);
    cudaStreamSynchronize(s);
    cudaStreamDestroy(s);
}
```

Each iteration spends ~50 μs on stream lifecycle. For a kernel that runs in 100 μs, that's 50% overhead.

**Good pattern:**

```cuda
cudaStream_t s;
cudaStreamCreate(&s);

for (int i = 0; i < N; i++) {
    kernel<<<g, b, 0, s>>>(args);
}
cudaStreamSynchronize(s);

cudaStreamDestroy(s);
```

Stream lifecycle cost is paid once, amortised over N iterations. No per-iteration overhead.

**Pool of streams for parallelism:**

```cuda
cudaStream_t streams[N_STREAMS];
for (int i = 0; i < N_STREAMS; i++) {
    cudaStreamCreate(&streams[i]);
}

for (int i = 0; i < num_jobs; i++) {
    int s = i % N_STREAMS;
    kernel<<<g, b, 0, streams[s]>>>(args);
}

// Cleanup at end
for (int i = 0; i < N_STREAMS; i++) {
    cudaStreamDestroy(streams[i]);
}
```

Round-robin job assignment to a fixed pool of streams. Each stream is reused.

**Number of streams:**

- **Too few** (e.g., 1): no parallelism, no overlap.
- **Too many** (e.g., 100+): driver overhead and resource contention. Beyond ~16 streams, returns diminish.
- **Sweet spot:** 4–16 streams for most workloads, plus a few extra for specific overlap patterns.

**Hyper-Q caveat:** Even with 32 hardware queues, 32 streams don't necessarily run truly concurrently. The actual concurrency depends on resource availability. Using 32 streams to "max out" concurrency is rarely better than using 8 well-organised streams.

**Stream destruction is async:**

`cudaStreamDestroy` is asynchronous — the call returns immediately, and the stream is destroyed when its pending work completes. So you can call it without first synchronising the stream. The driver handles cleanup.

**Interview insight:** A candidate who creates streams at startup and reuses them shows production CUDA design. Inner-loop creation is a beginner mistake.

### Q9. How do you implement multi-GPU parallelism in a single process using CUDA streams?

**Answer:**

For multi-GPU work in one process, each GPU needs its own context, its own streams, and its own data. The pattern:

```cuda
int num_gpus;
cudaGetDeviceCount(&num_gpus);

// Per-GPU resources
cudaStream_t streams[num_gpus];
float *d_buffers[num_gpus];

// Initialise
for (int g = 0; g < num_gpus; g++) {
    cudaSetDevice(g);
    cudaStreamCreate(&streams[g]);
    cudaMalloc(&d_buffers[g], size);
}

// Launch on each GPU
for (int g = 0; g < num_gpus; g++) {
    cudaSetDevice(g);
    kernel<<<grid, block, 0, streams[g]>>>(d_buffers[g]);
}

// Synchronise all GPUs
for (int g = 0; g < num_gpus; g++) {
    cudaSetDevice(g);
    cudaStreamSynchronize(streams[g]);
}
```

**Key points:**

1. **`cudaSetDevice` switches the current device.** All subsequent CUDA calls use that device until you switch again. The "current device" is per-host-thread.

2. **Each GPU has its own context.** Stream IDs are not shared across devices — `streams[g]` is meaningful only when the current device is `g`.

3. **Memory allocations are per-GPU.** `cudaMalloc` allocates on the current device. To copy between GPUs, use `cudaMemcpyPeer` or, after enabling peer access, regular `cudaMemcpyAsync`.

4. **Launches go to the current device's stream.** `kernel<<<g, b, 0, streams[g]>>>` requires the current device to match the stream's device.

**Multi-GPU with peer access:**

```cuda
// Enable peer access between all GPU pairs
for (int g1 = 0; g1 < num_gpus; g1++) {
    cudaSetDevice(g1);
    for (int g2 = 0; g2 < num_gpus; g2++) {
        if (g1 != g2) {
            int can;
            cudaDeviceCanAccessPeer(&can, g1, g2);
            if (can) cudaDeviceEnablePeerAccess(g2, 0);
        }
    }
}
```

Now any GPU can read/write any other's memory directly via NVLink (or PCIe for non-NVLink-connected pairs).

**Multi-process (NCCL-based):**

For HPC and deep learning, multi-process is more common: one process per GPU, processes coordinate via NCCL or MPI. Less complex within each process, more complex setup. Used by every major framework's distributed training.

**Threading model:**

- **One host thread per GPU:** simpler, more parallelism on the host side. Each thread `cudaSetDevice`s once and stays.
- **Single host thread, multiple GPUs:** must `cudaSetDevice` repeatedly, but can be cleaner for some patterns.

**Interview insight:** Knowing the device-context model — particularly that streams are per-device and you must `cudaSetDevice` before launches — is essential for any multi-GPU work. Many bugs come from forgetting to set the device.

### Q10. Describe the trade-offs between launching one large kernel vs many small kernels.

**Answer:**

For a given amount of total work, you can structure it as:

- **One big kernel** with many blocks doing different things internally.
- **Many small kernels**, each focused on one task.

These have very different performance characteristics.

**One big kernel — pros:**

1. **Lower launch overhead.** One launch (~5–10 μs) instead of many.

2. **Better data reuse.** Data loaded into shared memory or cache can be reused across phases of the work. Multiple small kernels would each load the data fresh.

3. **Reduced kernel boundary cost.** No need to flush state between kernels.

4. **Sometimes fewer global memory accesses.** Intermediate results stay in registers or shared memory across phases.

**One big kernel — cons:**

1. **Higher register pressure.** All phases compete for the same register file. Spills become more likely.

2. **Synchronisation complexity.** Phases must coordinate via `__syncthreads` or other mechanisms. Errors are subtle.

3. **Less flexibility.** All blocks run the same program. If different parts of the work need different launch configurations, a single kernel may have to compromise.

4. **Harder to optimise.** Profiling tools attribute everything to one kernel; the bottleneck within the kernel is harder to find.

**Many small kernels — pros:**

1. **Each is focused and easy to optimise.** A simple kernel can be tuned to perfection.

2. **Different launch configs per phase.** Each can use the best block size, shared memory, and register allocation for its specific work.

3. **Easier debugging.** Profile each one independently.

4. **Better cache utilisation per kernel.** Each kernel's working set is smaller and may fit in cache.

**Many small kernels — cons:**

1. **High launch overhead.** ~5–10 μs per launch. For very small kernels, this can dominate.

2. **Repeated memory traffic.** Intermediate results must be written to global memory at the end of one kernel and read back at the start of the next. Worse cache reuse.

3. **No sharing of state across kernels.** Registers and shared memory are reset.

**The threshold:**

- **Big kernel wins:** When phases reuse data significantly, when launch overhead would dominate small kernels, when the algorithm has natural cooperation between phases.

- **Small kernels win:** When phases are very different (different launch configs), when there's no data reuse, when launch overhead is small relative to per-kernel work.

**Modern alternative — kernel fusion:**

Compilers and frameworks (XLA, TVM, Triton) automatically fuse small kernels into larger ones to combine the benefits. Manual fusion is harder; automated fusion via JIT is the modern approach for high-performance ML.

**Modern alternative — CUDA graphs:**

If you have a fixed sequence of small kernels, capture them as a CUDA graph. The graph eliminates launch overhead by replacing many launches with one graph launch. Best of both worlds: small focused kernels with minimal launch cost.

**Interview insight:** A candidate who identifies the "fuse vs not" trade-off and mentions CUDA graphs or compiler fusion shows awareness of modern CUDA optimisation. The simple "always fuse" or "always split" answers miss the nuance.
