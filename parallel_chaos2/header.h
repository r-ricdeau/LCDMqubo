#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <sys/time.h>
#include <limits.h>
#include "MT.h"
#include "math.h"
#include "float.h"
#include <unistd.h>
#include <string>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <bitset>
#include <curand_kernel.h>

#define WARP_SIZE 32

#define N 1024
#define M 800
//#define N (2048)
//#define M 2000
//#define N 4096
//#define M 2601//actual

//#define N_THREADS 256
//#define BIT_PER_THREAD (N / N_THREADS)
#define BIT_PER_THREAD 4//<=32
//#define BIT_PER_THREAD 2//<=32
#define N_THREADS (N / BIT_PER_THREAD)

//#define N_BLOCKS 84//A6000
#define N_BLOCKS 142//RTX 6000 Ada
//#define N_BLOCKS 82//GeForce3090
#define QUEUE_SIZE N_BLOCKS

#define NGPUS 1
#define GPU_ID 0//If you use one specific GPU

#define STEP M
//#define STEP M * 10
//#define STEP 256

/* Parameters for LCDM */
//#define INTER_BIT_SAMPLING_INTERVAL 1
#define INTER_DECISION_SAMPLING_INTERVAL 1
#define THRESHOLD_Z 128
//#define INTER_BANDIT_INTERVAL *d_lag
//#define INTER_BANDIT_INTERVAL 1

#define CHAOS_SIZE 10000000
#define FORGET_RATE 0.99
#define REDUCTION_RATE 0.999
#define TH_DELTA 1

#define N_THRESHOLDS (N * N_BLOCKS)

// TODO
#define BIT_PER_LCDM 1
