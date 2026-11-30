#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cstdlib>
#include <ctime>
#include <chrono>
#include <iomanip>

#define BINS 256
#define N (1 << 24)

using namespace std;

// Check CUDA errors
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            cerr << "CUDA Error: " << cudaGetErrorString(err) \
                 << " at line " << __LINE__ << endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// --------------------------------------------------
// CPU HISTOGRAM
// --------------------------------------------------
void cpuHistogram(const vector<unsigned char>& input,
                  vector<unsigned int>& histogram)
{
    fill(histogram.begin(), histogram.end(), 0);

    for (int i = 0; i < N; i++) {
        histogram[input[i]]++;
    }
}

// --------------------------------------------------
// GPU GLOBAL ATOMIC HISTOGRAM
// --------------------------------------------------
__global__ void globalAtomicHistogram(
    const unsigned char* input,
    unsigned int* histogram,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        atomicAdd(&histogram[input[idx]], 1);
    }
}

// --------------------------------------------------
// GPU PRIVATISED HISTOGRAM
// --------------------------------------------------
__global__ void privatisedHistogram(
    const unsigned char* input,
    unsigned int* histogram,
    int n)
{
    // Local histogram stored in shared memory
    __shared__ unsigned int localHist[BINS];

    // Initialize shared histogram
    int tid = threadIdx.x;

    for (int i = tid; i < BINS; i += blockDim.x) {
        localHist[i] = 0;
    }

    __syncthreads();

    // Each thread processes input elements
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        atomicAdd(&localHist[input[idx]], 1);
    }

    __syncthreads();

    // Merge local histogram into global histogram
    for (int i = tid; i < BINS; i += blockDim.x) {
        atomicAdd(&histogram[i], localHist[i]);
    }
}

// --------------------------------------------------
// CHECK HISTOGRAM CORRECTNESS
// --------------------------------------------------
bool checkResults(const vector<unsigned int>& cpu,
                  const vector<unsigned int>& gpu)
{
    for (int i = 0; i < BINS; i++) {
        if (cpu[i] != gpu[i]) {
            return false;
        }
    }

    return true;
}

// --------------------------------------------------
// MAIN
// --------------------------------------------------
int main()
{
    srand(42);

    vector<unsigned char> input(N);
    vector<unsigned int> cpuHist(BINS, 0);
    vector<unsigned int> globalHist(BINS, 0);
    vector<unsigned int> privHist(BINS, 0);

    // true = Uniform data
    // false = Skewed data
    bool uniformData = true;

    // --------------------------------------------------
    // GENERATE INPUT DATA
    // --------------------------------------------------
    if (uniformData) {
        for (int i = 0; i < N; i++) {
            input[i] = rand() % BINS;
        }
    }
    else {
        for (int i = 0; i < N; i++) {
            if (rand() % 10 != 0)
                input[i] = 0;
            else
                input[i] = rand() % BINS;
        }
    }

    cout << "========================================\n";
    cout << " CUDA HISTOGRAM USING ATOMICS & PRIVATISATION\n";
    cout << "========================================\n";

    cout << "Input size: " << N << endl;
    cout << "Number of bins: " << BINS << endl;

    if (uniformData)
        cout << "Data type: Uniform\n";
    else
        cout << "Data type: Skewed\n";

    // --------------------------------------------------
    // CPU EXECUTION
    // --------------------------------------------------
    auto cpuStart = chrono::high_resolution_clock::now();

    cpuHistogram(input, cpuHist);

    auto cpuEnd = chrono::high_resolution_clock::now();

    double cpuTime = chrono::duration<double, milli>(
        cpuEnd - cpuStart).count();

    // --------------------------------------------------
    // CUDA MEMORY ALLOCATION
    // --------------------------------------------------
    unsigned char* d_input;
    unsigned int* d_globalHist;
    unsigned int* d_privHist;

    CUDA_CHECK(cudaMalloc(&d_input, N * sizeof(unsigned char)));
    CUDA_CHECK(cudaMalloc(&d_globalHist, BINS * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&d_privHist, BINS * sizeof(unsigned int)));

    CUDA_CHECK(cudaMemcpy(
        d_input,
        input.data(),
        N * sizeof(unsigned char),
        cudaMemcpyHostToDevice));

    // --------------------------------------------------
    // KERNEL CONFIGURATION
    // --------------------------------------------------
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    cout << "Threads per block: " << threads << endl;
    cout << "Number of blocks: " << blocks << endl;

    // --------------------------------------------------
    // GLOBAL ATOMIC HISTOGRAM
    // --------------------------------------------------
    CUDA_CHECK(cudaMemset(d_globalHist, 0,
                          BINS * sizeof(unsigned int)));

    // Warm-up
    globalAtomicHistogram<<<blocks, threads>>>(
        d_input, d_globalHist, N);

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemset(d_globalHist, 0,
                          BINS * sizeof(unsigned int)));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    globalAtomicHistogram<<<blocks, threads>>>(
        d_input, d_globalHist, N);

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float globalTime = 0;

    CUDA_CHECK(cudaEventElapsedTime(
        &globalTime, start, stop));

    CUDA_CHECK(cudaMemcpy(
        globalHist.data(),
        d_globalHist,
        BINS * sizeof(unsigned int),
        cudaMemcpyDeviceToHost));

    // --------------------------------------------------
    // PRIVATISED HISTOGRAM
    // --------------------------------------------------
    CUDA_CHECK(cudaMemset(d_privHist, 0,
                          BINS * sizeof(unsigned int)));

    // Warm-up
    privatisedHistogram<<<blocks, threads>>>(
        d_input, d_privHist, N);

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemset(d_privHist, 0,
                          BINS * sizeof(unsigned int)));

    CUDA_CHECK(cudaEventRecord(start));

    privatisedHistogram<<<blocks, threads>>>(
        d_input, d_privHist, N);

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float privTime = 0;

    CUDA_CHECK(cudaEventElapsedTime(
        &privTime, start, stop));

    CUDA_CHECK(cudaMemcpy(
        privHist.data(),
        d_privHist,
        BINS * sizeof(unsigned int),
        cudaMemcpyDeviceToHost));

    // --------------------------------------------------
    // CORRECTNESS
    // --------------------------------------------------
    bool globalCorrect = checkResults(cpuHist, globalHist);
    bool privCorrect = checkResults(cpuHist, privHist);

    // --------------------------------------------------
    // RESULTS
    // --------------------------------------------------
    cout << fixed << setprecision(4);

    cout << "\n========== PERFORMANCE RESULTS ==========\n";

    cout << "CPU Reference:       "
         << cpuTime << " ms\n";

    cout << "Global Atomic GPU:   "
         << globalTime << " ms\n";

    cout << "Privatised GPU:      "
         << privTime << " ms\n";

    cout << "\n========== CORRECTNESS ==========\n";

    cout << "Global Atomic: "
         << (globalCorrect ? "PASS" : "FAIL") << endl;

    cout << "Privatised:    "
         << (privCorrect ? "PASS" : "FAIL") << endl;

    cout << "\n========== SPEEDUP ==========\n";

    cout << "Global Atomic vs CPU: "
         << cpuTime / globalTime << "x\n";

    cout << "Privatised vs CPU:    "
         << cpuTime / privTime << "x\n";

    cout << "Privatised vs Global: "
         << globalTime / privTime << "x\n";

    // --------------------------------------------------
    // CLEANUP
    // --------------------------------------------------
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_globalHist));
    CUDA_CHECK(cudaFree(d_privHist));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaDeviceReset());

    return 0;
}
