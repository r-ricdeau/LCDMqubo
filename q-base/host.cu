#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <sys/time.h>
#include <limits.h>
#include <unistd.h>
#include <string>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <bitset>
#include <float.h>
#include "MT.h"
#include "math.h"

#define N (1024 * 2)
//#define N 529
#define NGPUS 1
#define N_THREADS 1024
#define N_BLOCKS ((N + N_THREADS - 1) / N_THREADS)
#define N_PER_BLOCK ((N + N_BLOCKS - 1) / N_BLOCKS)
//#define STEP (N * 1)
#define STEP 10000
#define INIT_T 100.0
#define INIT_PIN 100000.0
#define COOLING_RATE 1
#define RELAXING_RATE 0.99

#define TABU_SIZE 2

#define LEARNING_RATE 0.4
#define DISCOUNT_FACTOR 0.5
#define EPSILON 0.1

typedef struct {
  unsigned int x: 1;
  int delta: 30;
  unsigned int f: 1;
} spin;

typedef struct {
  float qv0_0;
  float qv0_1;
  float qv1_0;
  float qv1_1;
} qv;

#include "device.cu"

long long int Energy (short int**, short int*, spin*);
int genrand(int, int);

int main (int argc, char **argv)
{

  struct timeval t1, t2;
  // if (argc != 2 && argc != 3) {
  //   fprintf(stderr, "Usage:\n\t./sca QUBOmatrix\n");
  //   exit(-1);
  // }
  // if ((N & (N - 1)) != 0) {
  //   fprintf(stderr, "Error: N should be 2^k.\n");
  //   exit(-1);
  // }

  /* Host memory */
  short int *Q[N], *B;
  spin *sp, *best_sp, *init_sp;
  long long int E = 0, E_fromD = 0;
  float T = INIT_T, pin = INIT_PIN;
  unsigned int seed;
  B = new short int[N];
  int tabu[N] = {};
  for (long long i = 0; i < N; i++) {
    cudaHostAlloc((void**)&Q[i], sizeof(short int) * N, cudaHostAllocDefault);
  }
  cudaHostAlloc((void**)&sp, sizeof(spin) * N, cudaHostAllocDefault);
  cudaHostAlloc((void**)&best_sp, sizeof(spin) * N, cudaHostAllocDefault);
  cudaHostAlloc((void**)&init_sp, sizeof(spin) * N, cudaHostAllocDefault);

  /* Input */
  std::ifstream ifs(argv[1]);
  std::string s;
  int line = 0, word;

  if (argc == 2) {
    while (ifs && getline(ifs, s)) {
      std::istringstream iss(s);
      std::string tmp;      
      if (line == 0) {
	line++;
	continue;
      }
      //word = 0;//original-symmetric
      word = line;//csv-triangle
      //while (getline(iss, tmp, ' ')) {//original-symmetric
      while (getline(iss, tmp, ',')) {//csv-triangle
	sscanf(tmp.c_str(), "%hd", &Q[line - 1][word - 1]);
	if (line < word) {//csv-triangle
	  Q[word - 1][line - 1] = Q[line - 1][word - 1];
	}
	word++;
      }
      line++;
    }
    for (long long  i = 0; i < N; i++) {
      init_sp[i].x = 0;
      init_sp[i].delta = Q[i][i];
      B[i] = Q[i][i];
      Q[i][i] = 0;
    }
  } else {
    
    init_genrand(0);
    for (long long  i = 0; i < N; i++) {
      Q[i][i] = 0;
      B[i] = genrand(-1000, 1000);
      init_sp[i].x = 0;
      init_sp[i].delta = B[i];
      for (long long j = i + 1; j < N; j++) {
	Q[i][j] = genrand(-1000, 1000);
	Q[j][i] = Q[i][j];
      }
    }
  }

  /* check Q */
  // for (long long i = 0; i < N; i++) {
  //   for (long long j = 0; j < N; j++) {
  //     if (i > j) {
  // 	//printf("*");
  // 	if (Q[i][j] != Q[j][i]) printf("OUT!");
  //     }
  //     //printf("%d ", Q[i][j]);
      
  //   }
  //   //printf("\n");
  // }

  /* Device memory */
  short int *d_Q[NGPUS];//only one row
  spin *d_sp[NGPUS], *d_flipsp[NGPUS];
  int *d_numflip[NGPUS];
  unsigned int *d_seed[NGPUS];
  float *d_T[NGPUS], *d_pin[NGPUS];
  int *d_tabu[NGPUS];
  long long int *d_E[NGPUS], *d_bestE[NGPUS];
  qv *d_qv[NGPUS];

  for (int i = 0; i < NGPUS; i++) {
    cudaMalloc((short int**)&d_Q[i], sizeof(short int) * N);
    cudaMalloc((spin**)&d_sp[i], sizeof(spin) * N);
    cudaMalloc((spin**)&d_flipsp[i], sizeof(spin) * N * N_BLOCKS);
    cudaMalloc((int**)&d_numflip[i], sizeof(int) * N_BLOCKS);
    cudaMalloc((unsigned int**)&d_seed[i], sizeof(unsigned int));
    cudaMalloc((float**)&d_T[i], sizeof(float));
    cudaMalloc((float**)&d_pin[i], sizeof(float));
    cudaMalloc((int**)&d_tabu[i], sizeof(int) * N);
    cudaMemset(d_tabu[i], 0, sizeof(int) * N);
    cudaMemset(d_numflip[i], 0, sizeof(int) * N_BLOCKS);
    cudaMalloc((long long int**)&d_E[i], sizeof(long long int));
    cudaMemset(d_E[i], 0, sizeof(long long int));
    cudaMalloc((long long int**)&d_bestE[i], sizeof(long long int));
    cudaMemset(d_bestE[i], 0, sizeof(long long int));
    cudaMalloc((qv**)&d_qv[i], sizeof(qv) * N);
  }

  /* Memcpy h2d */
  for (long long i = 0; i < NGPUS; i++) {
    cudaSetDevice(i);
    // for (long long j = 0; j < N; j++) {
    //   cudaMemcpy(&d_Q[i][j * N], Q[j], sizeof(short int) * N, cudaMemcpyHostToDevice);
    // }
    cudaMemcpy(d_sp[i], init_sp, sizeof(spin) * N, cudaMemcpyHostToDevice);
  }

  std::cout << argv[1] << std::endl;
  printf("N %d, N_BLOCKS %d, STEP %d\n", N, N_BLOCKS, STEP);

  gettimeofday(&t1, NULL);

  int n_flip;
  /* Kernel */
  dim3 blocks(N_BLOCKS, 1);
  dim3 threads(N_THREADS, 1);

  /* init qv */
  for (int i = 0; i < NGPUS; i++) {
    cudaSetDevice(i);
    init_qv<<<blocks, threads>>>(d_sp[i], d_qv[i]);
  }

  qv h_qv[N] = {};
  float maxq = FLT_MIN;
  int flipid, maxqid;
  spin flipinfo;
  int mindelta, mindeltaid;
  for (int j = 0; j < STEP; j++) {
    seed = genrand(0, STEP);
    T *= COOLING_RATE;
    pin *= RELAXING_RATE;
    //printf("T %f pin %f\n", T, pin);
    for (int i = 0; i < NGPUS; i++) {
      cudaSetDevice(i);
      
      cudaMemcpy(d_T[i], &T, sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(d_seed[i], &seed, sizeof(unsigned int), cudaMemcpyHostToDevice);
      cudaMemcpy(d_pin[i], &pin, sizeof(float), cudaMemcpyHostToDevice);
      //search<<<blocks, threads>>>(d_Q[i], d_sp[i], d_flipsp[i], d_E[i], d_numflip[i]);
      //flip<<<blocks, threads>>>(d_sp[i], d_flipsp[i], d_numflip[i], d_T[i], d_pin[i], d_seed[i], d_tabu[i], d_qv[i]);

      cudaMemcpy(h_qv, d_qv[i], sizeof(qv) * N, cudaMemcpyDeviceToHost);
      cudaMemcpy(sp, d_sp[i], sizeof(spin) * N, cudaMemcpyDeviceToHost);

      if (genrand_real1() <= EPSILON) {
	flipinfo.delta = genrand(0, N - 1);
	flipinfo.x = sp[flipinfo.delta].x;
      } else {
	maxq = FLT_MIN;
	mindelta = INT_MAX;
	for (int k = 0; k < N; k++) {
	  //q-base
	  if (tabu[k] > 0) {//tabu
	    tabu[k]--;
	    continue;
	  }
	  if (sp[k].x == 0) {
	    if (h_qv[k].qv0_1 > maxq) {
	      //if (h_qv[k].qv0_1 - h_qv[k].qv0_0 > maxq) {
	      maxq = h_qv[k].qv0_1;
	      maxqid = k;
	    }
	  } else {
	    if (h_qv[k].qv1_0 > maxq) {
	      //if (h_qv[k].qv1_0 - h_qv[k].qv1_1 > maxq) {
	      maxq = h_qv[k].qv1_0;
	      maxqid = k;
	    }
	  }
	  //delta-base
	  if (sp[k].delta < mindelta) {
	    mindelta = sp[k].delta;
	    mindeltaid = k;
	  }
	}
	flipinfo.delta = maxqid;//q-base	
	//flipinfo.delta = mindeltaid;//delta-base
	tabu[flipinfo.delta] = TABU_SIZE;
	flipinfo.x = sp[flipinfo.delta].x;
      }
      //update<<<blocks, threads>>>(d_Q[i], d_sp[i], d_flipsp[i], d_numflip[i]);
      n_flip = 1;
      //cudaMemcpy(&n_flip, d_numflip[i], sizeof(int), cudaMemcpyDeviceToHost);
      cudaMemset(d_numflip[i], n_flip, sizeof(int));
      cudaMemcpy(d_flipsp[i], &flipinfo, sizeof(spin), cudaMemcpyHostToDevice);

      printf("%d %d\n", flipinfo.delta, flipinfo.x);

      //if (n_flip == 0) {
      // if (j % 100 == 99) {
      // 	//go back to zero
      // 	cudaMemcpy(d_sp[i], init_sp, sizeof(spin) * N, cudaMemcpyHostToDevice);
      // 	cudaMemset(d_E[i], 0, sizeof(long long int));
      // 	continue;
      // }

      for (int k = 0; k < n_flip; k++) {
	cudaMemcpy(d_Q[i], Q[flipinfo.delta], sizeof(short int) * N, cudaMemcpyHostToDevice);
      	update_one<<<blocks, threads>>>(d_Q[i], d_sp[i], d_flipsp[i], d_E[i], d_bestE[i]);
	
	cudaMemcpy(&E_fromD, d_E[i], sizeof(long long int), cudaMemcpyDeviceToHost);	
	if (E_fromD < E) {
	  //printf("%lld -> %lld\n",  E, E_fromD); //slow
	  E = E_fromD;
	  cudaMemcpy(best_sp, d_sp[i], sizeof(spin) * N, cudaMemcpyDeviceToHost);
	  //printf("***** %lld\n", Energy(Q, B, best_sp));
	}
      }
      update_qv<<<blocks, threads>>>(d_sp[i], d_qv[i], d_flipsp[i]);

      /* go to the best solution during updates */
      //cudaMemcpy(d_E[i], &E, sizeof(long long int), cudaMemcpyHostToDevice);
      //cudaMemcpy(d_sp[i], best_sp, sizeof(spin) * N, cudaMemcpyHostToDevice);
      
      printf("\t num_flip %d\n", n_flip);
    }
  }

  gettimeofday(&t2, NULL);

  /* Memcpy d2h */
  long long int minE = LLONG_MAX;
  int minblock;
  for (int i = 0; i < NGPUS; i++) {
    cudaSetDevice(i);
    //cudaMemcpy(sp, d_sp[i], sizeof(spin) * N, cudaMemcpyDeviceToHost);

    cudaMemcpy(&E_fromD, d_E[i], sizeof(long long int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&E, d_bestE[i], sizeof(long long int), cudaMemcpyDeviceToHost);

    for (int j = 0; j < N; j++) {
      printf("%d", best_sp[j].x);
    }
    printf("\n");
    printf("\nEnergy: %lld, Best Energy: %lld\n", E_fromD, E);
    printf("True energy: %lld\n", Energy(Q, B, best_sp));
    printf("time %lf sec.\n", (t2.tv_sec - t1.tv_sec) + (t2.tv_usec - t1.tv_usec) * 1.0E-6);
  }

  /* Free memory */
  for (int i = 0; i < NGPUS; i++) {
    cudaFree(d_Q[i]);
    cudaFree(d_sp[i]);
    cudaFree(d_flipsp[i]);
    cudaFree(d_numflip[i]);
    cudaFree(d_T[i]);
    cudaFree(d_pin[i]);
    cudaFree(d_seed[i]);
    cudaFree(d_tabu[i]);
    cudaFree(d_E[i]);
    cudaFree(d_bestE[i]);
    cudaFree(d_qv[i]);
  }
  for (int i = 0; i < N; i++) {
    cudaFreeHost(Q[i]);
  }
  cudaFreeHost(sp);
  cudaFreeHost(best_sp);
  cudaFreeHost(init_sp);
  delete[] B;


  /* geterror */
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::cout << "CUDA error: " << cudaGetErrorString(err) << std::endl;
  }
  
  return 0;
}

long long int Energy (short int **Q, short int *B, spin *sp)
{
  long long int e = 0;

  for (long long  i = 0; i < N; i++) {
    e += B[i] * sp[i].x;
    for (long long j = i + 1; j < N; j++) {
      e += Q[i][j] * sp[i].x * sp[j].x;
    }
  }

  return e;
}

int genrand (int a, int b)
{
  if (a > b) {
    exit(-1);
  }
  return genrand_int31() % (b - a + 1) + a;
}
