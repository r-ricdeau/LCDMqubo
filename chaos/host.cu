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
#define Q_MIN SHRT_MIN
#define Q_MAX SHRT_MAX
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
//#define STEP 1//chaosflip
#define SEARCH_STEP M
#define ITERATION 100
//#define FIX_TABU 0 //basic BVF
#define FIX_TABU 10 //extended BVF
#define TABU_SIZE 30
//#define TABU_SIZE 0

/* Parameters for LCDM */
#define INTER_BIT_SAMPLING_INTERVAL 5
#define INTER_DECISION_SAMPLING_INTERVAL 5
#define THRESHOLD_Z 16
//#define CHAOS_SIZE (INTER_DECISION_SAMPLING_INTERVAL * (M - 1) + INTER_BIT_SAMPLING_INTERVAL * 10)
//#define CHAOS_SIZE (INTER_DECISION_SAMPLING_INTERVAL * (M - 1) + INTER_BIT_SAMPLING_INTERVAL * 10) + N_BLOCKS - 1
#define CHAOS_SIZE 2000000
#define FORGET_RATE 0.99
#define TH_DELTA 1
//#define BTREE_SIZE M //chaos flip
#define BTREE_SIZE 4096
#define LOG_BTREE_SIZE 12

unsigned int X[N_THREADS] = {};
int B[N];
long long int DeltaE[N] = {};
long long int E;
long long int *BestE[NGPUS];
unsigned int *BestX[NGPUS];

int genrand (int, int);
int genrand_simple (int);
long long int Energy (short int*);

struct flipinfo {
  signed int flipthread : 8;
  unsigned int flipbit : 8;
};

#include "qubosolver.cu"
//#include "original.cu"
//#include "cyclicmin.cu"
//#include "2arm.cu"

int main (int argc, char **argv)
{
  if (argc != 3) {
    fprintf(stderr, "Usage:\n\t./a.out txtfile chaos_data\n");
    exit(-1);
  }
  if (N < M) {
    fprintf(stderr, "Error: M should not be greater than N.\n");
    exit(-1);
  }
  if ((N & (N - 1)) != 0) {
    fprintf(stderr, "Error: N should be 2^k.\n");
    exit(-1);
  }

  //plot file
  FILE* f;
  f = fopen("plot.py", "w");
  fprintf(f, "n = np.array([");
  double a[2 * M] = {};
  double tr, tr_before = 0.0;

  /* Host memory */
  short int *Q, *chaos;
  int *h_DeltaE[NGPUS];
  cudaHostAlloc((void**)&Q, sizeof(short int) * N * N, cudaHostAllocDefault);
  cudaHostAlloc((void**)&chaos, sizeof(short int) * CHAOS_SIZE, cudaHostAllocDefault);
  for (int i = 0; i < NGPUS; i++) {
    i = GPU_ID;
    cudaSetDevice(i);
    cudaHostAlloc((int**)&h_DeltaE[i], sizeof(int) * N * QUEUE_SIZE, cudaHostAllocDefault);
  }

  /* read problem file */
  std::ifstream ifs(argv[1]);
  std::string s;
  int line = 0, word;

  while (ifs && getline(ifs, s)) {
    std::istringstream iss(s);
    std::string tmp;
    if (line == 0) {
      line++;
      continue;
    }
    //word = line;//upper-triangle
    word = 0;//symmetric matrix
    //while (getline(iss, tmp, ',')) {//CSV
    while (getline(iss, tmp, ' ')) {//not CSV
      sscanf(tmp.c_str(), "%hd", &Q[(line - 1) * N + word - 1]);
      if (line < word) {
	//Q[(word - 1) * N + line - 1] = Q[(line - 1) * N + word - 1];//upper-triangle
      }
      word++;
    }  
    line++;    
  }

  /* read chaos data */
  std::ifstream ifs2(argv[2]);
  line = 0;
  while (ifs2 && getline(ifs2, s)) {
    //std::cout << s << std::endl;
    sscanf(s.c_str(), "%hd", &chaos[line]);
    //chaos[line] *= 2;
    line++;
    if (line >= CHAOS_SIZE) break;
  }

  struct timeval t1, t2;

  init_genrand((unsigned int)time(NULL));

  for (int i = 0; i < N; i++) {
    DeltaE[i] = Q[i * N + i];
  }

  std::cout << argv[1] << std::endl;
  printf("N %d, BIT_PER_THREAD %d, N_BLOCKS %d, QUEUE_SIZE %d, STEP %d\n", N, BIT_PER_THREAD, N_BLOCKS, QUEUE_SIZE, STEP);

  //Multi-GPU
  int ngpus;
  cudaGetDeviceCount(&ngpus);
  for (int i = 0; i < ngpus; i++) {
    cudaDeviceProp devProp;
    cudaGetDeviceProperties(&devProp, i);
    printf("Device %d has compute capability %d.%d.\n", i, devProp.major, devProp.minor);
  }
  if (NGPUS > ngpus) {
    fprintf(stderr, "NGPUS must not exceed %d!\n", ngpus);
    exit(-1);
  }

  /* Device memory */
  short int *d_W[NGPUS];
  int *d_fixvalue[NGPUS];
  int *d_Q[NGPUS];
  int *d_DeltaE[NGPUS];
  long long int *d_BestE[NGPUS], *d_minE[NGPUS], *d_BestE_before[NGPUS];
  unsigned int *d_BestX[NGPUS];
  unsigned int *d_fixedX[NGPUS], *d_fixedXV[NGPUS], *d_fixedTabu[NGPUS];  
  int *d_fixedbit[NGPUS], *d_fixedvalue[NGPUS], *d_gpuid[NGPUS];
  unsigned int *d_flips[NGPUS];
  int *d_depth[NGPUS], *d_bestblock[NGPUS];
  int *d_tabu[NGPUS];
  short int *d_chaos[NGPUS];
  
  int *d_btth[NGPUS], *d_bttrial0[NGPUS], *d_bttrial1[NGPUS];
  float *d_btreward0[NGPUS], *d_btreward1[NGPUS];

  int *d_bttrial0tmp[NGPUS], *d_bttrial1tmp[NGPUS];
  float *d_btreward0tmp[NGPUS], *d_btreward1tmp[NGPUS];
  int *d_hid[NGPUS];

  float reward0tmp[BTREE_SIZE], reward1tmp[BTREE_SIZE];

  for (int i = 0; i < N; i++) {
    B[i] = Q[i * N + i];
    Q[i * N + i] = 0;
  }

  for (int i = 0; i < NGPUS; i++) {
    i = GPU_ID;
    BestE[i] = (long long int*)malloc(sizeof(long long int) * QUEUE_SIZE);
    BestX[i] = (unsigned int*)malloc(sizeof(unsigned int) * N_THREADS * QUEUE_SIZE);
  }

  //for (int i = NGPUS - 1; i >= 0; i--) {
  for (int i = 0; i < NGPUS; i++) {
    i = GPU_ID;
    cudaSetDevice(i);
    cudaMalloc((short int**)&d_W[i], sizeof(short int) * N * N);
    cudaMalloc((int**)&d_fixvalue[i], sizeof(int) * N_BLOCKS);
    cudaMalloc((int**)&d_Q[i], sizeof(int) * N);
    cudaMalloc((int**)&d_DeltaE[i], sizeof(int) * N * QUEUE_SIZE);
    cudaMalloc((unsigned int**)&d_BestX[i], sizeof(unsigned int) * N_THREADS * QUEUE_SIZE);// best solutions x QUEUE_SIZE
    cudaMalloc((unsigned int**)&d_fixedX[i], sizeof(unsigned int) * N_THREADS * QUEUE_SIZE);
    cudaMalloc((unsigned int**)&d_fixedXV[i], sizeof(unsigned int) * N_THREADS * QUEUE_SIZE);
    cudaMalloc((unsigned int**)&d_fixedTabu[i], sizeof(unsigned int) * N * QUEUE_SIZE);
    cudaMalloc((int**)&d_fixedbit[i], sizeof(int) * QUEUE_SIZE);
    cudaMalloc((int**)&d_fixedvalue[i], sizeof(int) * QUEUE_SIZE);
    cudaMalloc((long long int**)&d_BestE[i], sizeof(long long int) * QUEUE_SIZE);// best energy x QUEUE_SIZE
    cudaMalloc((long long int**)&d_BestE_before[i], sizeof(long long int) * QUEUE_SIZE);// best energy x QUEUE_SIZE
    cudaMalloc((long long int**)&d_minE[i], sizeof(long long int));
    cudaMalloc((unsigned int**)&d_flips[i], sizeof(unsigned int));// for evaluting throughput
    cudaMalloc((int**)&d_gpuid[i], sizeof(int));
    cudaMalloc((int**)&d_depth[i], sizeof(int));
    cudaMalloc((int**)&d_bestblock[i], sizeof(int));
    cudaMalloc((int**)&d_tabu[i], sizeof(int) * N * QUEUE_SIZE);
    cudaMalloc((short int**)&d_chaos[i], sizeof(short int) * CHAOS_SIZE);
    cudaMalloc((int**)&d_btth[i], sizeof(int) * BTREE_SIZE);
    cudaMalloc((int**)&d_bttrial0[i], sizeof(int) * BTREE_SIZE);
    cudaMalloc((int**)&d_bttrial1[i], sizeof(int) * BTREE_SIZE);
    cudaMalloc((float**)&d_btreward0[i], sizeof(float) * BTREE_SIZE);
    cudaMalloc((float**)&d_btreward1[i], sizeof(float) * BTREE_SIZE);
    cudaMalloc((int**)&d_bttrial0tmp[i], sizeof(int) * BTREE_SIZE);
    cudaMalloc((int**)&d_bttrial1tmp[i], sizeof(int) * BTREE_SIZE);
    cudaMalloc((float**)&d_btreward0tmp[i], sizeof(float) * BTREE_SIZE);
    cudaMalloc((float**)&d_btreward1tmp[i], sizeof(float) * BTREE_SIZE);
    cudaMalloc((int**)&d_hid[i], sizeof(int) * N_BLOCKS);
  
    cudaMemcpy((void *)d_W[i], Q, sizeof(short int) * N * N, cudaMemcpyHostToDevice);
    cudaMemcpy((void *)d_chaos[i], chaos, sizeof(short int) * CHAOS_SIZE, cudaMemcpyHostToDevice);
    cudaMemcpy((void *)d_Q[i], B, sizeof(int) * N, cudaMemcpyHostToDevice);
    for (int j = 0; j < QUEUE_SIZE; j++) {
      cudaMemcpy(&d_DeltaE[i][j * N], B, sizeof(int) * N, cudaMemcpyHostToDevice);
    }
    cudaMemset(d_BestX[i], 0, sizeof(unsigned int) * N_THREADS * QUEUE_SIZE);
    cudaMemset(d_fixedX[i], 0, sizeof(unsigned int) * N_THREADS * QUEUE_SIZE);
    cudaMemset(d_fixedXV[i], 0, sizeof(unsigned int) * N_THREADS * QUEUE_SIZE);
    cudaMemset(d_fixedTabu[i], 0, sizeof(unsigned int) * N * QUEUE_SIZE);
    cudaMemset(d_BestE[i], 0, sizeof(long long int) * QUEUE_SIZE);
    cudaMemset(d_BestE_before[i], 0, sizeof(long long int) * QUEUE_SIZE);
    cudaMemcpy(d_gpuid[i], &i, sizeof(int), cudaMemcpyHostToDevice);
  }

  dim3 blocks(N_BLOCKS, 1);
  dim3 threads(N_THREADS, 1);
  
  cudaStream_t stream1[NGPUS];
  for (int i = 0; i < NGPUS; i++) {
    i = GPU_ID;
    //for (int i = NGPUS - 1; i >= 0; i--) {
    cudaSetDevice(i);
    cudaStreamCreateWithFlags(&stream1[i], cudaStreamNonBlocking);
  }

  unsigned int flips[NGPUS];
  
  gettimeofday(&t1, NULL);

  for (int i = 0; i < NGPUS; i++) {
    i = GPU_ID;
    cudaSetDevice(i);
    init_btree<<<blocks, threads>>>(d_btth[i], d_bttrial0[i], d_bttrial1[i], d_btreward0[i], d_btreward1[i]);
  }

  int continuous_fix = 0, fix_bit = -1, new_value[2];
  int continuous_block = 0, accept_block = -1;

  /* for plot */
  long long int best_of_best_e = 0;
  int best_step;

  float sum_reward = 0.0;
  for (int j = 0; j < STEP; j++) {
    /* Search */
    for (int i = 0; i < NGPUS; i++) {
      i = GPU_ID;
      cudaSetDevice(i);
      cudaMemcpy(d_depth[i], &j, sizeof(int), cudaMemcpyHostToDevice);
      cudaMemset(d_minE[i], 0, sizeof(long long int));
      cudaMemset(d_tabu[i], 0, sizeof(int) * N * QUEUE_SIZE);
      qubosolver2<<<blocks, threads>>>(d_Q[i], d_W[i], d_DeltaE[i], d_BestE[i], d_BestE_before[i], d_BestX[i], d_flips[i], d_gpuid[i], d_depth[i], d_fixedX[i], d_fixedXV[i], d_fixedTabu[i], d_fixedbit[i], d_fixedvalue[i], d_tabu[i], d_chaos[i], d_btth[i], d_bttrial0[i], d_bttrial1[i], d_btreward0[i], d_btreward1[i], d_bttrial0tmp[i], d_bttrial1tmp[i], d_btreward0tmp[i], d_btreward1tmp[i], d_fixvalue[i], d_hid[i]);
      qubosolver2_2<<<blocks, threads>>>(d_Q[i], d_W[i], d_DeltaE[i], d_BestE[i], d_BestE_before[i], d_BestX[i], d_flips[i], d_gpuid[i], d_depth[i], d_fixedX[i], d_fixedXV[i], d_fixedTabu[i], d_fixedbit[i], d_fixedvalue[i], d_tabu[i], d_chaos[i], d_btth[i], d_bttrial0[i], d_bttrial1[i], d_btreward0[i], d_btreward1[i], d_bttrial0tmp[i], d_bttrial1tmp[i], d_btreward0tmp[i], d_btreward1tmp[i], d_fixvalue[i], d_hid[i]);

      //copy reward
      cudaMemcpy(reward0tmp, d_btreward0tmp[i], sizeof(float) * BTREE_SIZE, cudaMemcpyDeviceToHost);
      cudaMemcpy(reward1tmp, d_btreward1tmp[i], sizeof(float) * BTREE_SIZE, cudaMemcpyDeviceToHost);
      
      update_btree<<<blocks, threads>>>(d_btth[i], d_bttrial0[i], d_bttrial1[i], d_btreward0[i], d_btreward1[i], d_bttrial0tmp[i], d_bttrial1tmp[i], d_btreward0tmp[i], d_btreward1tmp[i]);      
      //if (j > 10) {
      //min_block<<<blocks, threads>>>(d_minE[i], d_BestE[i], d_bestblock[i], d_fixedbit[i], d_fixedvalue[i], d_fixedX[i], d_fixedXV[i], d_fixedTabu[i], d_fixvalue[i]);
      max_diff_block<<<blocks, threads>>>(d_minE[i], d_BestE[i], d_bestblock[i], d_fixedbit[i], d_fixedvalue[i], d_fixedX[i], d_fixedXV[i], d_fixedTabu[i], d_fixvalue[i], d_depth[i]);
      cudaMemcpy(new_value, d_fixedbit[i], sizeof(int) * 2, cudaMemcpyDeviceToHost);
      update_fixedTabu<<<blocks, threads>>>(d_fixedTabu[i]);
      //print_th<<<blocks, threads>>>(d_btth[i]);
      //}
      copy_X<<<blocks, threads>>>(d_BestE[i], d_BestX[i], d_DeltaE[i]);
      qubosolver2_3<<<blocks, threads>>>(d_BestE[i], d_BestE_before[i]);

      if (new_value[0] == fix_bit) {
	continuous_fix++;
      } else {
	fix_bit = new_value[0];	
	continuous_fix = 0;
      }
      if (new_value[1] == accept_block) {
	continuous_block++;
      } else {
	accept_block = new_value[1];
	continuous_block = 0;
      }
      if ((continuous_fix > 1) || (continuous_block > 3)) {
	printf("continuous flip or block!\n");
	//init_btree<<<blocks, threads>>>(d_btth[i], d_bttrial0[i], d_bttrial1[i], d_btreward0[i], d_btreward1[i]);
	//init_fixedTabu<<<blocks, threads>>>(d_fixedTabu[i], d_fixedX[i], d_fixedXV[i]);
	continuous_fix = 0;
	fix_bit = -1;
	continuous_block = 0;
	accept_block = -1;
      }
      //if (j % FIX_TABU == FIX_TABU - 1) {
      	//init_btree<<<blocks, threads>>>(d_btth[i], d_bttrial0[i], d_bttrial1[i], d_btreward0[i], d_btreward1[i]);
      	//init_btree2<<<blocks, threads>>>(d_btth[i], d_bttrial0[i], d_bttrial1[i], d_btreward0[i], d_btreward1[i]);
      	//init_th<<<blocks, threads>>>(d_btth[i]);
      //}
      //init_btree<<<blocks, threads>>>(d_btth[i], d_bttrial0[i], d_bttrial1[i], d_btreward0[i], d_btreward1[i]);
      
      //chaosflip<<<blocks, threads>>>(d_W[i], d_DeltaE[i], d_BestE[i], d_BestX[i], d_flips[i], d_gpuid[i], d_depth[i], d_fixedX[i], d_fixedXV[i], d_fixedTabu[i], d_fixedbit[i], d_fixedvalue[i], d_tabu[i], d_chaos[i], d_btth[i], d_bttrial0[i], d_bttrial1[i], d_btreward0[i], d_btreward1[i]);

      //copy_X2<<<blocks, threads>>>(d_BestE[i], d_BestX[i], d_DeltaE[i], d_bestblock[i]);

      /* for plot energy */      
      cudaMemcpy(BestE[i], d_BestE[i], sizeof(long long int) * QUEUE_SIZE, cudaMemcpyDeviceToHost);
      long long int tmp_e = 0;
      int best_block;
      for (int k = 0; k < QUEUE_SIZE; k++) {
      	if (BestE[i][k] < tmp_e) {
      	  tmp_e = BestE[i][k];
      	}
	if (tmp_e < best_of_best_e) {
	  best_of_best_e = tmp_e;
	  best_step = j;
	}
      }
      //fprintf(f, "%lld, ", tmp_e);

      /* for plot reward */      
      // tr = 0.0;
      // cudaMemcpy(a, d_ucb_eval[i], sizeof(double) * 2 * M, cudaMemcpyDeviceToHost);
      // for (int k = 0; k < 2 * M; k++) {
      // 	tr += a[k];
      // }
      // fprintf(f, "%f, ", (tr - tr_before) / N_BLOCKS);
      // tr_before = tr;

      for (int k = 0; k < BTREE_SIZE; k++) {
	sum_reward += reward0tmp[k];
	sum_reward += reward1tmp[k];
      }
      //fprintf(f, "%f, ", sum_reward / (LOG_BTREE_SIZE * N_BLOCKS / 2));
      fprintf(f, "%f, ", sum_reward);
    }
  }

  /* Copy results */
  for (int i = 0; i < NGPUS; i++) {
    i = GPU_ID;
    cudaSetDevice(i);
    cudaMemcpy(BestE[i], d_BestE[i], sizeof(long long int) * QUEUE_SIZE, cudaMemcpyDeviceToHost);
    cudaMemcpy(BestX[i], d_BestX[i], sizeof(unsigned int) * N_THREADS * QUEUE_SIZE, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_DeltaE[i], d_DeltaE[i], sizeof(int) * N * QUEUE_SIZE, cudaMemcpyDeviceToHost);
  }
  
  gettimeofday(&t2, NULL);
  cudaDeviceSynchronize();
  for (int i = 0; i< NGPUS; i++) {
    i = GPU_ID;
    cudaSetDevice(i);
    cudaMemcpy(&flips[i], d_flips[i], sizeof(unsigned int), cudaMemcpyDeviceToHost);
  }

  for (int i = 0; i < NGPUS; i++) {
    i = GPU_ID;
    cudaSetDevice(i);
    cudaStreamDestroy(stream1[i]);
  }

  int best_gpu, best_block;
  long long int best_e = 0;
  long long int worst_e = LLONG_MIN;
  long long int ave_e = 0;
  for (int gpuid = 0; gpuid < NGPUS; gpuid++) {
    gpuid = GPU_ID;
    for (int j = 0; j < QUEUE_SIZE; j++) {
      for (int i = 0; i < N_THREADS; i++) {
	X[i] = BestX[gpuid][N_THREADS * j + i];
	//X[i] = BestX[0][i];
      }
      E = Energy(Q);
      printf("%lld (verification: %lld)\n", BestE[gpuid][j], E);
      //printf("%lld (verification: %lld)\n", BestE[0][0], E);
      if (E < best_e) {
	best_gpu = gpuid;
	best_block = j;
	best_e = E;
      }
      if (E > worst_e) {
	worst_e = E;
      }
      ave_e += E;
    }
  }
  ave_e /= NGPUS * QUEUE_SIZE;
  printf("Best:\n");
  for (int i = 0; i < N_THREADS; i++) {
    X[i] = BestX[best_gpu][N_THREADS * best_block + i];
  }
  E = Energy(Q);
  printf("%lld (verification: %lld)\n", BestE[best_gpu][best_block], E);
  printf("Worst energy: %lld\nAverage energy: %lld\n", worst_e, ave_e);

  // plot
  fprintf(f, "])\n");
  fclose(f);

  for (int i = 0; i < NGPUS; i++) {
    i = GPU_ID;
    free(BestE[i]);
    free(BestX[i]);
    cudaFree(d_W[i]);
    cudaFree(d_fixvalue[i]);
    cudaFree(d_Q[i]);
    cudaFree(d_DeltaE[i]);
    cudaFree(d_BestE[i]);
    cudaFree(d_BestE_before[i]);
    cudaFree(d_minE[i]);
    cudaFree(d_BestX[i]);
    cudaFree(d_fixedX[i]);
    cudaFree(d_fixedTabu[i]);
    cudaFree(d_fixedbit[i]);
    cudaFree(d_fixedvalue[i]);
    cudaFree(d_gpuid[i]);
    cudaFree(d_depth[i]);
    cudaFree(d_bestblock[i]);
    cudaFree(d_tabu[i]);
    cudaFree(d_chaos[i]);
    cudaFreeHost(h_DeltaE[i]);
    cudaFree(d_btth[i]);
    cudaFree(d_bttrial0[i]);
    cudaFree(d_bttrial1[i]);
    cudaFree(d_btreward0[i]);
    cudaFree(d_btreward1[i]);
    cudaFree(d_bttrial0tmp[i]);
    cudaFree(d_bttrial1tmp[i]);
    cudaFree(d_btreward0tmp[i]);
    cudaFree(d_btreward1tmp[i]);
    cudaFree(d_hid[i]);
  }
  cudaFreeHost(Q);
  cudaFreeHost(chaos);
  
  printf("time = %lf sec.\n", (t2.tv_sec - t1.tv_sec) + (t2.tv_usec - t1.tv_usec)*1.0E-6);

  long int sum_flips = 0;
  for (int i = 0; i < NGPUS; i++) {
    i = GPU_ID;
    //for (int i = NGPUS - 1; i >= 0; i--) {
    sum_flips += flips[i];
    printf("flips[%d] = %u\n", i, flips[i]);
  }
  
  printf("flips %ld\n", sum_flips);
  printf("flips/s = %e\n", (float)sum_flips/(float)((t2.tv_sec - t1.tv_sec) + (t2.tv_usec - t1.tv_usec)*1.0E-6));
  printf("eval/s = %e\n", (float)(sum_flips)/(float)(((t2.tv_sec - t1.tv_sec) + (t2.tv_usec - t1.tv_usec)*1.0E-6)/M));

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) std::cout << "CUDA error: " << cudaGetErrorString(err) << std::endl;

  int device;
  cudaDeviceProp prop;
  int activeWarps, maxWarps, numBlocks;

  cudaGetDevice(&device);
  cudaGetDeviceProperties(&prop, device);

  //cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, minsa, N_THREADS, 0);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, qubosolver2, N_THREADS, 0);
  //cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, gpusa, N_THREADS, 0);
  activeWarps = numBlocks * N_THREADS / prop.warpSize;
  maxWarps = prop.maxThreadsPerMultiProcessor / prop.warpSize;

  std::cout << "NumBlocks: " << numBlocks << std::endl;
  std::cout << "Active warps: " << activeWarps << ", Max warps: " << maxWarps << std::endl;
  std::cout << "Occupancy: " << (double)activeWarps / maxWarps * 100 << "%" << std::endl;
  
  std::cout << "Best of best: " << best_of_best_e << " at " << best_step << std::endl; 
  
  return 0;
}

int genrand (int a, int b)
{
  if (a > b) {
    fprintf(stderr, "Error occured in genrand.\n");
    exit(-1);
  }
  return genrand_int31() % (b - a + 1) + a;
  //return genrand_int32() % (b - a + 1) + a;
}

int genrand_simple (int a)
{
  return genrand_int31() % (a + 1);
}

long long int Energy (short int *QQ)
{
  long long int e = 0;
  
  int nis = 0;//
  int nis2 = 0;

  //for (int i = 0; i < N; i++) {
  for (int i = 0; i < M; i++) {
    e += B[i] * ((int)(X[i % N_THREADS] >> (i / N_THREADS)) & 1);
    printf("%d", (int)(X[i % N_THREADS] >> (i / N_THREADS)) & 1);
    //printf("%d: %d\n", i, (int)(X[i % N_THREADS] >> (i / N_THREADS)) & 1);
    if (((int)(X[i % N_THREADS] >> (i / N_THREADS)) & 1) == 0) nis++;//
    if (((int)(X[i % N_THREADS] >> (i / N_THREADS)) & 1) == 1) nis2++;//
    for (int j = i + 1; j < M; j++) {
      e += QQ[i * N + j] * ((int)(X[i % N_THREADS] >> (i / N_THREADS)) & 1) * ((int)(X[j % N_THREADS] >> (j / N_THREADS)) & 1);
      if (((int)(X[i % N_THREADS] >> (i / N_THREADS)) & 1) * ((int)(X[j % N_THREADS] >> (j / N_THREADS)) & 1) == 1) {
	if (QQ[i * N + j] != 0) {
	  //printf("%d!", QQ[i * N + j]);//
	}
      }
    }
  }
  printf("\n");
  
  //printf("count %d %d\n", nis, nis2);//

  return e;
}
