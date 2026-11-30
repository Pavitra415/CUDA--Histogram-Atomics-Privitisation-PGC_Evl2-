# CUDA Histogram Using Atomics & Privatisation

## Overview

This project implements histogram computation using CUDA and compares the performance of different approaches:

- CPU Reference Implementation
- GPU Global Atomic Histogram
- GPU Privatised Histogram using Shared Memory

The goal is to study how atomic contention affects GPU performance and how shared-memory privatisation can reduce contention.

## Problem Statement

A histogram counts the frequency of each value in a dataset. In GPU computing, multiple threads may attempt to update the same histogram bin simultaneously, causing atomic contention.

This project explores two GPU approaches:

1. **Global Atomic:** Threads directly update the histogram in global memory using `atomicAdd()`.
2. **Privatisation:** Each thread block creates a local histogram in shared memory and merges its results into the global histogram.

## Implementation

### CPU Histogram

The CPU sequentially processes the input elements and increments the corresponding histogram bin. It serves as the reference implementation for correctness verification.

### Global Atomic Histogram

GPU threads directly update bins in global memory using atomic operations.

```cpp
atomicAdd(&histogram[input[i]], 1);
```

Atomic operations ensure correctness when multiple threads update the same bin simultaneously.

### Privatised Histogram

Each CUDA block maintains a local histogram in shared memory. Threads update this local histogram, and the block's partial histogram is subsequently merged into the global histogram.

This reduces global atomic contention.

## Experimental Setup

- **GPU:** NVIDIA GeForce RTX 5060 Ti
- **Input size:** 16,777,216 elements (2^24)
- **Histogram bins:** 256
- **Data types:** Uniform and Skewed
- **Timing:** CUDA Events
- **Correctness:** GPU results compared against CPU reference

### Data Distributions

**Uniform Data:** Values are distributed approximately equally across the 256 bins.

**Skewed Data:** Approximately 90% of the input values are concentrated in Bin 0, creating high contention.

## Performance Results

| Implementation | Uniform (ms) | Skewed (ms) |
|---|---:|---:|
| CPU Reference | 30 | 42 |
| GPU Global Atomic | 2.4753 | 6.4187 |
| GPU Privatised | 0.5477 | 0.5305 |

## Speedup

| Dataset | Privatisation Speedup |
|---|---:|
| Uniform | 4.52× |
| Skewed | 12.10× |

## Key Observations

- Global atomic performance decreases significantly for skewed data due to contention on frequently accessed bins.
- Shared-memory privatisation reduces global memory contention.
- The privatised implementation achieves better performance for both uniform and skewed datasets.
- The largest improvement occurs with skewed data, where contention is high.
- Both GPU implementations produce results matching the CPU reference.

## Conclusion

This project demonstrates how CUDA atomic operations enable correct parallel histogram computation and how shared-memory privatisation improves performance by reducing global atomic contention.

Privatisation is particularly effective for skewed datasets where many threads attempt to update the same histogram bin.

## Technologies Used

- C++
- CUDA
- NVIDIA GPU
- Shared Memory
- Atomic Operations
- CUDA Events for Performance Measurement


## 📸 Screenshots

### GPU Information
![GPU Information](screenshots/GPU_info.jpeg)

### CUDA Version
![CUDA Version](screenshots/CUDA_version.jpeg)

### CUDA Diagnostic
![CUDA Diagnostic](screenshots/Cuda_Diagnostic.jpeg)

### Global Atomic Histogram
![Global Atomic Histogram](screenshots/Global_atomic_Histogram.jpeg)

### Privatised Histogram
![Privatised Histogram](screenshots/Privatised_Histogram.jpeg)

### Uniform Dataset Results
![Uniform Results](screenshots/Uniform_Final_Results.jpeg)

### Skewed Dataset
![Skewed Data](screenshots/Skewed_data.jpeg)

### Skewed Dataset Results
![Skewed Results](screenshots/Skewed_Final_Results.jpeg)
