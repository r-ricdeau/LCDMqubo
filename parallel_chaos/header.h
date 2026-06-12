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

//#define N 32768
//#define N 16384
#define N (2048)
#define M 2000//actual

//#define N_THREADS 256
//#define BIT_PER_THREAD (N / N_THREADS)
#define BIT_PER_THREAD 4//<=32
#define N_THREADS (N / BIT_PER_THREAD)

#define N_BLOCKS 84//A6000
//#define N_BLOCKS 82//GeForce3090
#define QUEUE_SIZE N_BLOCKS

#define NGPUS 1
#define GPU_ID 0//If you use one specific GPU

#define STEP M
//#define STEP 100
#define SEARCH_STEP M
#define ITERATION 100
//#define FIX_TABU 0 //basic BVF
#define FIX_TABU 10 //extended BVF
#define TABU_SIZE 30
//#define TABU_SIZE M

/* Parameters for LCDM */
#define INTER_BIT_SAMPLING_INTERVAL 5
#define INTER_DECISION_SAMPLING_INTERVAL 5
#define THRESHOLD_Z 16
//#define CHAOS_SIZE (INTER_DECISION_SAMPLING_INTERVAL * (M - 1) + INTER_BIT_SAMPLING_INTERVAL * 10)
//#define CHAOS_SIZE (INTER_DECISION_SAMPLING_INTERVAL * (M - 1) + INTER_BIT_SAMPLING_INTERVAL * 10) + N_BLOCKS - 1
#define CHAOS_SIZE 2000000
#define FORGET_RATE 0.99
//#define FORGET_RATE 1
#define TH_DELTA 1

#define BTREE_SIZE 2
#define LOG_BTREE_SIZE 1
 
#define N_THRESHOLDS (BTREE_SIZE * M * N_BLOCKS)
