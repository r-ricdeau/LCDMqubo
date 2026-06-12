#include "header.h"

unsigned int X[N_THREADS] = {};
int B[N]; //W_ii
long long int DeltaE[N] = {};
long long int E;
long long int *BestE[NGPUS], *BestBestE[NGPUS];
unsigned int *BestX[NGPUS];

int genrand (int, int);
int genrand_simple (int);
long long int Energy (short int*);

struct flipinfo {
  signed int flipthread : 8;
  unsigned int flipbit : 8;
};

#include "qubosolver.cu"

int main (int argc, char **argv)
{
  if (argc != 4) {
    fprintf(stderr, "Usage:\n\t./parachaos txtfile chaos_data inter_decision_lag\n");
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

  int lag = atoi(argv[3]);
  printf("lag %d\n", lag);

  //plot file
  FILE* f;
  f = fopen("plot.py", "w");
  // fprintf(f, "n = np.array([");

  /* Host memory */
  short int *Q, *chaos;
  int *h_DeltaE[NGPUS];
  int *h_btth;//for plot
  int *h_trial4cdr;
  int *h_reward4cdr;
  cudaHostAlloc((void**)&Q, sizeof(short int) * N * N, cudaHostAllocDefault);
  cudaHostAlloc((void**)&chaos, sizeof(short int) * CHAOS_SIZE, cudaHostAllocDefault);
  cudaHostAlloc((void**)&h_btth, sizeof(int) * N_THRESHOLDS, cudaHostAllocDefault);
  cudaHostAlloc((void**)&h_trial4cdr, sizeof(int) * N_BLOCKS, cudaHostAllocDefault);
  cudaHostAlloc((void**)&h_reward4cdr, sizeof(int) * N_BLOCKS, cudaHostAllocDefault);
  for (int i = 0; i < NGPUS; i++) {
#if NGPUS == 1
    i = GPU_ID;
#endif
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
    //chaos[line] *= 0.5;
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
  int *d_Q[NGPUS];
  int *d_DeltaE[NGPUS], *d_OldDeltaE[NGPUS];
  long long int *d_BestE[NGPUS], *d_minE[NGPUS], *d_BestE_before[NGPUS], *d_thE[NGPUS], *d_TruthE[NGPUS];
  unsigned int *d_BestX[NGPUS], *d_TruthX[NGPUS];
  int *d_gpuid[NGPUS];
  unsigned int *d_flips[NGPUS];
  int *d_depth[NGPUS], *d_bestblock[NGPUS];
  short int *d_chaos[NGPUS];
  
  int *d_btth[NGPUS], *d_bttrial0[NGPUS], *d_bttrial1[NGPUS];
  float *d_btreward0[NGPUS], *d_btreward1[NGPUS];

  int *d_hid[NGPUS];
  int *d_updated[NGPUS], *d_count_same[NGPUS];

  int *d_trial4cdr[NGPUS];
  int *d_reward4cdr[NGPUS];

  int *d_lag;
  /* End Device memory */

  for (int i = 0; i < N; i++) {
    B[i] = Q[i * N + i];
    Q[i * N + i] = 0;
  }

  for (int i = 0; i < NGPUS; i++) {
#if NGPUS == 1
    i = GPU_ID;
#endif
    BestE[i] = (long long int*)malloc(sizeof(long long int) * QUEUE_SIZE);
    BestBestE[i] = (long long int*)calloc(QUEUE_SIZE, sizeof(long long int));
    BestX[i] = (unsigned int*)malloc(sizeof(unsigned int) * N_THREADS * QUEUE_SIZE);
  }

  /* Memory allocation */
  cudaMalloc((void**)&d_lag, sizeof(int));
  cudaMemcpy(d_lag, &lag, sizeof(int), cudaMemcpyHostToDevice);
  for (int i = 0; i < NGPUS; i++) {
#if NGPUS == 1
    i = GPU_ID;
#endif
    cudaSetDevice(i);
    cudaMalloc((short int**)&d_W[i], sizeof(short int) * N * N);
    cudaMalloc((int**)&d_Q[i], sizeof(int) * N);
    cudaMalloc((int**)&d_DeltaE[i], sizeof(int) * N * QUEUE_SIZE);
    cudaMalloc((int**)&d_OldDeltaE[i], sizeof(int) * N * QUEUE_SIZE);
    
    cudaMalloc((unsigned int**)&d_BestX[i], sizeof(unsigned int) * N_THREADS * QUEUE_SIZE);// best solutions x QUEUE_SIZE
    cudaMalloc((unsigned int**)&d_TruthX[i], sizeof(unsigned int) * N_THREADS * QUEUE_SIZE);// best solutions x QUEUE_SIZE
    cudaMalloc((long long int**)&d_BestE[i], sizeof(long long int) * QUEUE_SIZE);// best energy x QUEUE_SIZE
    cudaMalloc((long long int**)&d_TruthE[i], sizeof(long long int) * QUEUE_SIZE);// ground truth energy x QUEUE_SIZE
    cudaMalloc((long long int**)&d_BestE_before[i], sizeof(long long int) * QUEUE_SIZE);// best energy x QUEUE_SIZE
    cudaMalloc((long long int**)&d_minE[i], sizeof(long long int));
    cudaMalloc((long long int**)&d_thE[i], sizeof(long long int) * 2);
    cudaMalloc((unsigned int**)&d_flips[i], sizeof(unsigned int));// for evaluting throughput
    cudaMalloc((int**)&d_gpuid[i], sizeof(int));
    cudaMalloc((int**)&d_depth[i], sizeof(int));
    cudaMalloc((int**)&d_bestblock[i], sizeof(int));
    
    cudaMalloc((short int**)&d_chaos[i], sizeof(short int) * CHAOS_SIZE);
    cudaMalloc((int**)&d_btth[i], sizeof(int) * N_THRESHOLDS);
    cudaMalloc((int**)&d_bttrial0[i], sizeof(int) * N_THRESHOLDS);
    cudaMalloc((int**)&d_bttrial1[i], sizeof(int) * N_THRESHOLDS);
    cudaMalloc((float**)&d_btreward0[i], sizeof(float) * N_THRESHOLDS);
    cudaMalloc((float**)&d_btreward1[i], sizeof(float) * N_THRESHOLDS);
    cudaMalloc((int**)&d_hid[i], sizeof(int) * N_BLOCKS);
    cudaMalloc((int**)&d_updated[i], sizeof(int) * N_BLOCKS);
    cudaMalloc((int**)&d_count_same[i], sizeof(int) * N_BLOCKS);

    cudaMalloc((int**)&d_trial4cdr[i], sizeof(int) * N_BLOCKS);
    cudaMalloc((int**)&d_reward4cdr[i], sizeof(int) * N_BLOCKS);
  
    cudaMemcpy((void *)d_W[i], Q, sizeof(short int) * N * N, cudaMemcpyHostToDevice);
    cudaMemcpy((void *)d_chaos[i], chaos, sizeof(short int) * CHAOS_SIZE, cudaMemcpyHostToDevice);
    cudaMemcpy((void *)d_Q[i], B, sizeof(int) * N, cudaMemcpyHostToDevice);
    for (int j = 0; j < QUEUE_SIZE; j++) {
      cudaMemcpy(&d_DeltaE[i][j * N], B, sizeof(int) * N, cudaMemcpyHostToDevice);
    }
    cudaMemset(d_BestX[i], 0, sizeof(unsigned int) * N_THREADS * QUEUE_SIZE);
    cudaMemset(d_BestE[i], 0, sizeof(long long int) * QUEUE_SIZE);
    cudaMemset(d_TruthE[i], 0, sizeof(long long int) * QUEUE_SIZE);
    cudaMemset(d_BestE_before[i], 0, sizeof(long long int) * QUEUE_SIZE);
    cudaMemset(d_count_same[i], 0, sizeof(int) * QUEUE_SIZE);
    cudaMemcpy(d_gpuid[i], &i, sizeof(int), cudaMemcpyHostToDevice);
  }
  /* End Memory allocation */

  dim3 blocks(N_BLOCKS, 1);
  dim3 threads(N_THREADS, 1);  
  cudaStream_t stream1[NGPUS];
  for (int i = 0; i < NGPUS; i++) {
#if NGPUS == 1
    i = GPU_ID;
#endif
    //for (int i = NGPUS - 1; i >= 0; i--) {
    cudaSetDevice(i);
    cudaStreamCreateWithFlags(&stream1[i], cudaStreamNonBlocking);
  }

  unsigned int flips[NGPUS];  
  gettimeofday(&t1, NULL);
  for (int i = 0; i < NGPUS; i++) {
#if NGPUS == 1
    i = GPU_ID;
#endif
    cudaSetDevice(i);
    init_btree<<<blocks, threads>>>(d_btth[i], d_bttrial0[i], d_bttrial1[i], d_btreward0[i], d_btreward1[i]);
    init_cdr<<<blocks, threads>>>(d_trial4cdr[i], d_reward4cdr[i]);
  }

  int continuous_fix = 0, fix_bit = -1, new_value[2];
  int continuous_block = 0, accept_block = -1;

  /* for plot */
  long long int best_of_best_e = 0;
  int best_of_best_block;
  int best_step;
  int best_block;

  for (int j = 0; j < STEP; j++) {
    /* Search */
    for (int i = 0; i < NGPUS; i++) {
#if NGPUS == 1
    i = GPU_ID;
#endif
      cudaSetDevice(i);
      cudaMemcpy(d_depth[i], &j, sizeof(int), cudaMemcpyHostToDevice);
      cudaMemset(d_minE[i], 0, sizeof(long long int));
      qubosolver2<<<blocks, threads>>>(d_Q[i], d_W[i], d_DeltaE[i], d_OldDeltaE[i], d_BestE[i], d_BestE_before[i], d_BestX[i], d_flips[i], d_gpuid[i], d_depth[i], d_chaos[i], d_btth[i], d_bttrial0[i], d_bttrial1[i], d_btreward0[i], d_btreward1[i], d_hid[i], d_updated[i], d_TruthE[i], d_count_same[i], d_lag);
      
      //copy_X<<<blocks, threads>>>(d_BestE[i], d_BestX[i], d_DeltaE[i]);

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
	continuous_fix = 0;
	fix_bit = -1;
	continuous_block = 0;
	accept_block = -1;
      }      
      if (j % STEP == STEP / 2) {
      	//init_btree<<<blocks, threads>>>(d_btth[i], d_bttrial0[i], d_bttrial1[i], d_btreward0[i], d_btreward1[i]);
      	//init_th<<<blocks, threads>>>(d_btth[i], d_updated[i]);
      }
      init_th<<<blocks, threads>>>(d_btth[i], d_bttrial0[i], d_bttrial1[i], d_btreward0[i], d_btreward1[i], d_updated[i], d_count_same[i]);
      //init_btree<<<blocks, threads>>>(d_btth[i], d_bttrial0[i], d_bttrial1[i], d_btreward0[i], d_btreward1[i]);

      /* for plot energy */      
      cudaMemcpy(BestE[i], d_BestE[i], sizeof(long long int) * QUEUE_SIZE, cudaMemcpyDeviceToHost);
      long long int tmp_e = 0, tmp_e2 = LLONG_MIN;
      for (int k = 0; k < QUEUE_SIZE; k++) {
      	if (BestE[i][k] < tmp_e) {
      	  tmp_e = BestE[i][k];
	  best_block = k;
      	}
	if (BestE[i][k] > tmp_e2) {
	  tmp_e2 = BestE[i][k];
	}
	if (tmp_e < best_of_best_e) {
	  best_of_best_e = tmp_e;
	  best_of_best_block = k;
	  best_step = j;
	}
	if (BestE[i][k] < BestBestE[i][k]) {
	  BestBestE[i][k] = BestE[i][k];
	}
      }
      fprintf(f, "%lld, ", tmp_e);
      
      cudaMemcpy(d_bestblock[i], &best_block, sizeof(int), cudaMemcpyHostToDevice);
      //cudaMemcpy(&d_thE[i][0], &tmp_e, sizeof(long long int), cudaMemcpyHostToDevice);
      cudaMemcpy(&d_thE[i][1], &tmp_e2, sizeof(long long int), cudaMemcpyHostToDevice);
      //copy_X2<<<blocks, threads>>>(d_BestE[i], d_BestX[i], d_DeltaE[i], d_bestblock[i]);      

      //update<<<blocks, threads>>>(d_chaos[i], d_depth[i], d_btth[i], d_bttrial0[i], d_bttrial1[i], d_btreward0[i], d_btreward1[i], d_BestE[i], d_thE[i], d_BestX[i]);
      set_ground_truth<<<blocks, threads>>>(d_TruthX[i], d_BestX[i], d_updated[i], d_BestE[i], d_TruthE[i], d_count_same[i]);
      update2<<<blocks, threads>>>(d_chaos[i], d_depth[i], d_btth[i], d_bttrial0[i], d_bttrial1[i], d_btreward0[i], d_btreward1[i], d_BestE[i], d_thE[i], d_BestX[i], d_DeltaE[i], d_bestblock[i], d_updated[i], d_TruthX[i], d_trial4cdr[i], d_reward4cdr[i], d_lag);

      /* for plot thresholds */
      cudaMemcpy(h_btth, d_btth[i], sizeof(int) * N_THRESHOLDS, cudaMemcpyDeviceToHost);
      //fprintf(f, "%d, ", h_btth[0]);

      // for time-to-solution
      // if (tmp_e <= -6593) {
      // 	j = STEP;
      // }
      
    }
  }

  /* Copy results */
  for (int i = 0; i < NGPUS; i++) {
#if NGPUS == 1
    i = GPU_ID;
#endif
    cudaSetDevice(i);
    cudaMemcpy(BestE[i], d_BestE[i], sizeof(long long int) * QUEUE_SIZE, cudaMemcpyDeviceToHost);
    cudaMemcpy(BestX[i], d_BestX[i], sizeof(unsigned int) * N_THREADS * QUEUE_SIZE, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_DeltaE[i], d_DeltaE[i], sizeof(int) * N * QUEUE_SIZE, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_trial4cdr, d_trial4cdr[i], sizeof(int) * N_BLOCKS, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_reward4cdr, d_reward4cdr[i], sizeof(int) * N_BLOCKS, cudaMemcpyDeviceToHost);
  }
  
  gettimeofday(&t2, NULL);
  cudaDeviceSynchronize();
  for (int i = 0; i< NGPUS; i++) {
#if NGPUS == 1
    i = GPU_ID;
#endif
    cudaSetDevice(i);
    cudaMemcpy(&flips[i], d_flips[i], sizeof(unsigned int), cudaMemcpyDeviceToHost);
  }

  for (int i = 0; i < NGPUS; i++) {
#if NGPUS == 1
    i = GPU_ID;
#endif
    cudaSetDevice(i);
    cudaStreamDestroy(stream1[i]);
  }

  int best_gpu;
  long long int best_e = 0;
  long long int worst_e = LLONG_MIN;
  long long int ave_e = 0;
  for (int gpuid = 0; gpuid < NGPUS; gpuid++) {
#if NGPUS == 1
    gpuid = GPU_ID;
#endif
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
  // fprintf(f, "])\n");
  fclose(f);

  for (int i = 0; i < NGPUS; i++) {
#if NGPUS == 1
    i = GPU_ID;
#endif
    free(BestX[i]);
    cudaFree(d_W[i]);
    cudaFree(d_Q[i]);
    cudaFree(d_DeltaE[i]);
    cudaFree(d_OldDeltaE[i]);
    cudaFree(d_BestE[i]);
    cudaFree(d_TruthE[i]);
    cudaFree(d_thE[i]);
    cudaFree(d_BestE_before[i]);
    cudaFree(d_minE[i]);
    cudaFree(d_BestX[i]);
    cudaFree(d_TruthX[i]);
    cudaFree(d_gpuid[i]);
    cudaFree(d_depth[i]);
    cudaFree(d_bestblock[i]);
    cudaFree(d_chaos[i]);
    cudaFreeHost(h_DeltaE[i]);
    cudaFree(d_btth[i]);
    cudaFree(d_bttrial0[i]);
    cudaFree(d_bttrial1[i]);
    cudaFree(d_btreward0[i]);
    cudaFree(d_btreward1[i]);
    cudaFree(d_hid[i]);
    cudaFree(d_updated[i]);
    cudaFree(d_count_same[i]);
    cudaFree(d_trial4cdr[i]);
    cudaFree(d_reward4cdr[i]);
  }
  cudaFreeHost(Q);
  cudaFreeHost(h_btth);
  cudaFreeHost(chaos);
  cudaFree(d_lag);
  
  printf("time = %lf sec.\n", (t2.tv_sec - t1.tv_sec) + (t2.tv_usec - t1.tv_usec)*1.0E-6);

  long int sum_flips = 0;
  for (int i = 0; i < NGPUS; i++) {
#if NGPUS == 1
    i = GPU_ID;
#endif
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

  // CDR
  float cdr_ave, cdr_min, cdr_max;
  cdr_ave = 0; cdr_min = 1.0, cdr_max = 0.0;
  printf("trial %d, reward %d\n", h_trial4cdr[0], h_reward4cdr[0]);
  printf("Best CDR %f\n", (float)h_reward4cdr[best_of_best_block] / (float)h_trial4cdr[best_of_best_block]);
  for (int i = 0; i < N_BLOCKS; i++) {
    //printf(" %f(%lld)", h_reward4cdr[i] / (float)h_trial4cdr[i], BestE[0][i]);
    printf("%f,", (float)h_reward4cdr[i] / (float)h_trial4cdr[i]);
    cdr_ave += (float)h_reward4cdr[i] / (float)h_trial4cdr[i];
    if ((float)h_reward4cdr[i] / (float)h_trial4cdr[i] > cdr_max) cdr_max = (float)h_reward4cdr[i] / (float)h_trial4cdr[i];
    if ((float)h_reward4cdr[i] / (float)h_trial4cdr[i] < cdr_min) cdr_min = (float)h_reward4cdr[i] / (float)h_trial4cdr[i];
  }
  printf("\n");
  for (int i = 0; i < N_BLOCKS; i++) {
    printf("%lld,", BestBestE[0][i]);
  }
  printf("\n");
  cdr_ave /= (float)N_BLOCKS;
  printf("\n\n");
  printf("CDR max %f, min %f, ave %f\n", cdr_max, cdr_min, cdr_ave);
  cudaFreeHost(h_trial4cdr);
  cudaFreeHost(h_reward4cdr);
  for (int i = 0; i < NGPUS; i++) {
#if NGPUS == 1
    i = GPU_ID;
#endif
    free(BestE[i]);
    free(BestBestE[i]);
  }
  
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
