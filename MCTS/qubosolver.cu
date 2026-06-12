// TODO
// improve UCB
// go back to 0? set reward in [0, 1], not limited to 0, 0.5, 1.0?
// increase the number of simulations
// retain best of best?
// different searches from a tabu search

__global__
void init_ucb (int *d_trial, float *d_totalreward, const int* __restrict__ d_gpuid) {

  unsigned int h, h2;
  
  if (blockIdx.x > 1) return;

  for (int i = 0; i < BIT_PER_THREAD; i++) {
    if (threadIdx.x + N_THREADS * i >= M) continue;
    h = *d_gpuid * 2 * M + blockIdx.x * M + threadIdx.x + N_THREADS * i;
    h = ((h >> 16) ^ h) * 0x45d9f3b;
    h = ((h >> 16) ^ h) * 0x45d9f3b;
    h = (h >> 16) ^ h;
    h2 = h % 50;
    d_trial[blockIdx.x * M + threadIdx.x + N_THREADS * i] = 1;
    d_totalreward[blockIdx.x * M + threadIdx.x + N_THREADS * i] = 0.5;
  }
  return;
}

__global__
void qubosolver2 (const short int* __restrict__ d_W, int* d_DeltaE, long long int *d_BestE, unsigned int *d_BestX, unsigned int *d_flips, const int* __restrict__ d_gpuid, int *d_depth, unsigned int *d_fixedX, unsigned int *d_fixedXV, unsigned int *d_fixedTabu, int *d_fixedbit, int *d_fixedvalue, int *d_tabu, int *d_trial, float *d_totalreward, long long int *d_maxUCB) {
  /* ToDo
     consider tree search, etc.  ???
     max_ucb instead of min_block?
  */

  int DeltaE[BIT_PER_THREAD], BestDeltaE[BIT_PER_THREAD];
  unsigned int X, BestX;
  int min;
  unsigned int h, h_id, h_best;
  int total_trial = M + *d_depth;
  float maxucb;
  int r_trial[BIT_PER_THREAD];
  float r_totalreward[BIT_PER_THREAD];
  
  __shared__ long long int s_CurrentE, s_BeforeE;
  __shared__ int DeltaEtmp[N_THREADS];
  __shared__ float UCBtmp[N_THREADS];
  __shared__ int flip;
  __shared__ unsigned int unfix;
  __shared__ unsigned int flipvalue;
  __shared__ unsigned int flips;//for evaluating flips/s
  __shared__ long long int minE;
  struct flipinfo f;

  X = d_BestX[blockIdx.x * N_THREADS + threadIdx.x];

  for (int i = 0; i < BIT_PER_THREAD; i++) {
    DeltaE[i] = (int)d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i];
    r_trial[i] = d_trial[blockIdx.x * UCB_PER_BLOCK + threadIdx.x + N_THREADS * i];
    r_totalreward[i] = d_totalreward[blockIdx.x * UCB_PER_BLOCK + threadIdx.x + N_THREADS * i];
  }
  __syncthreads();

  h = *d_depth * QUEUE_SIZE * NGPUS + blockIdx.x + *d_gpuid * QUEUE_SIZE;

  if (threadIdx.x == 0) {
    s_CurrentE = d_BestE[blockIdx.x];
    flips = 0;
  }
  __syncthreads();

  /* straight search */
  for (;;) {
    f.flipthread = 0;
    f.flipbit = 0;
    min = INT_MAX >> 10;
    for (int k = 0; k < BIT_PER_THREAD; k++) {
      if ((min > DeltaE[k]) && (d_fixedTabu[threadIdx.x + N_THREADS * k] > 0) && (((d_fixedXV[threadIdx.x] >> k) & 1) != ((X >> k) & 1))) {
	min = DeltaE[k];
	f.flipbit = k;
      }
    }
    DeltaEtmp[threadIdx.x] = (min << 10) + threadIdx.x;
    __syncthreads();

    for (int k = N_THREADS / 2; k > 0; k >>= 1) {
      __syncthreads();
      if ((threadIdx.x < k) && (DeltaEtmp[threadIdx.x] > DeltaEtmp[threadIdx.x + k])) {
	DeltaEtmp[threadIdx.x] = DeltaEtmp[threadIdx.x + k];
      }
    }
    __syncthreads();
    if ((int)threadIdx.x == (int)(DeltaEtmp[0] & 1023)) {
      f.flipthread = -1;
      flip = threadIdx.x + N_THREADS * f.flipbit;
      flipvalue = (X >> f.flipbit) & 1;
    }
    __syncthreads();
    __threadfence_block();
    if (DeltaEtmp[0] == (INT_MAX >> 10) << 10) {
      break;
    }
    /* flip */
    for (int k = 0; k < BIT_PER_THREAD; k++) {
      DeltaE[k] += (int)((1 - 2 * (int)(flipvalue ^ (((X >> k) & 1)))) * (int)d_W[flip * N + (threadIdx.x + N_THREADS * k)]);
      if (threadIdx.x + N_THREADS * k == flip) {
	s_CurrentE += DeltaE[k];
	DeltaE[k] = -DeltaE[k];
	X ^= ((unsigned int)1) << k;
	flips++;
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    minE = LLONG_MAX;
  }
  __syncthreads();

  h = ((h >> 16) ^ h) * 0x45d9f3b;
  h = ((h >> 16) ^ h) * 0x45d9f3b;
  h = (h >> 16) ^ h;

  /* determine h_id with ucb */
  maxucb = -FLT_MAX;
  for (int k = 0 ; k < BIT_PER_THREAD; k++) {
    if (threadIdx.x + N_THREADS * k >= UCB_PER_BLOCK) continue;
    if (blockIdx.x * UCB_PER_BLOCK + threadIdx.x + N_THREADS * k >= 2 * M) continue;
    if (r_totalreward[k] / r_trial[k] + UCB_C * sqrt(log(total_trial) / r_trial[k]) > maxucb) {
      maxucb = r_totalreward[k] / r_trial[k] + UCB_C * sqrt(log(total_trial) / r_trial[k]);
      f.flipbit = k;
    }
  }
  UCBtmp[threadIdx.x] = maxucb;
  DeltaEtmp[threadIdx.x] = blockIdx.x * UCB_PER_BLOCK + threadIdx.x + N_THREADS * f.flipbit;
  __syncthreads();

  for (int k = N_THREADS / 2; k > 0; k >>= 1) {
    __syncthreads();
    if ((threadIdx.x < k) && (UCBtmp[threadIdx.x] < UCBtmp[threadIdx.x + k])) {
      UCBtmp[threadIdx.x] = UCBtmp[threadIdx.x + k];
      DeltaEtmp[threadIdx.x] = DeltaEtmp[threadIdx.x + k];
    }
  }
  __syncthreads();
      
  h_id = (DeltaEtmp[0] / (2 * UCB_PER_BLOCK)) * UCB_PER_BLOCK + DeltaEtmp[0] % UCB_PER_BLOCK;
           
  if (threadIdx.x == 0) {
    flip = h_id;
    //if (blockIdx.x <= 10) {////
    //printf("fix %d %d trial %d total %d ucb %lf totalreward %f\n", h_id, DeltaEtmp[0], d_ucb[DeltaEtmp[0]].trial, total_trial, UCBtmp[0], d_ucb[DeltaEtmp[0]].total_reward);
    //}
    if (d_fixedTabu[h_id] > 0) {
      unfix = 1;
    } else {
      unfix = 0;
    }
    s_BeforeE = s_CurrentE;
  }
  __syncthreads();
      

  if (threadIdx.x == h_id % N_THREADS) {
    flipvalue = (blockIdx.x + 1) % 2;
    flip = (X >> (h_id / N_THREADS)) & 1;
  }
  __syncthreads();
  __threadfence_block();

  /*  flip a fixed bit h_id if needed */
  if (flipvalue == flip) {
    for (int k = 0; k < BIT_PER_THREAD; k++) {
      DeltaE[k] += (int)((1 - 2 * (int)(flipvalue ^ (((X >> k) & 1)))) * (int)d_W[h_id * N + (threadIdx.x + N_THREADS * k)]);
      if (threadIdx.x + N_THREADS * k == h_id) {
	s_CurrentE += DeltaE[k];
	DeltaE[k] = -DeltaE[k];
	X ^= ((unsigned int)1) << k;
	flips++;
      }
    }
  }
  __syncthreads();
  __threadfence_block();
  
  // Tabu search
  for (int i = 0; i < SEARCH_STEP; i++) {
    __syncthreads();
    f.flipthread = 0;
    f.flipbit = 0;
    min = INT_MAX >> 10;

    for (int k = 0; k < BIT_PER_THREAD; k++) {
      if ((min > DeltaE[k]) && ((threadIdx.x + N_THREADS * k != h_id) || (unfix == 1)) && (d_fixedTabu[threadIdx.x + N_THREADS * k] == 0) && (d_tabu[blockIdx.x * N + threadIdx.x + N_THREADS * k] <= 0) && (threadIdx.x + N_THREADS * k < M)) {
	min = DeltaE[k];
	f.flipbit = k;	
      }
    }
    DeltaEtmp[threadIdx.x] = (min << 10) + threadIdx.x;
    __syncthreads();

    for (int k = N_THREADS / 2; k > 0; k >>= 1) {
      __syncthreads();
      if ((threadIdx.x < k) && (DeltaEtmp[threadIdx.x] > DeltaEtmp[threadIdx.x + k])) {
	DeltaEtmp[threadIdx.x] = DeltaEtmp[threadIdx.x + k];
      }
    }
    __syncthreads();
    if ((int)threadIdx.x == (int)(DeltaEtmp[0] & 1023)) {
      f.flipthread = -1;
      flip = threadIdx.x + N_THREADS * f.flipbit;
      flipvalue = (X >> f.flipbit) & 1;
    }
    __syncthreads();
    __threadfence_block();

    /* flip */
    for (int k = 0; k < BIT_PER_THREAD; k++) {
      DeltaE[k] += (int)((1 - 2 * (int)(flipvalue ^ (((X >> k) & 1)))) * (int)d_W[flip * N + (threadIdx.x + N_THREADS * k)]);
      if (threadIdx.x + N_THREADS * k == flip) {
	s_CurrentE += DeltaE[k];
	DeltaE[k] = -DeltaE[k];
	X ^= ((unsigned int)1) << k;
	d_tabu[blockIdx.x * N + threadIdx.x + N_THREADS * k] = TABU_SIZE;
	flips++;	    
      } else {
	d_tabu[blockIdx.x * N + threadIdx.x + N_THREADS * k]--;
      }
    }
    __syncthreads();
    __threadfence_block();

    //store best
    if (s_CurrentE < minE) {
      BestX = X;
      h_best = h_id;
      for (int k = 0; k < BIT_PER_THREAD; k++) {
	BestDeltaE[k] = DeltaE[k];
      }
      __syncthreads();
      if (threadIdx.x == 0) {
	minE = s_CurrentE;
      }
    }
    __syncthreads();
  }

  __syncthreads();
      
  /* update ucb */ 

  //koko
  if (threadIdx.x == 0) {    
    d_trial[(h_id / UCB_PER_BLOCK) * (2 * UCB_PER_BLOCK) + (blockIdx.x % 2) * UCB_PER_BLOCK + h_id % UCB_PER_BLOCK] += 1;
    //atomicAdd(&d_trial[(h_id / UCB_PER_BLOCK) * (2 * UCB_PER_BLOCK) + (blockIdx.x % 2) * UCB_PER_BLOCK + h_id % UCB_PER_BLOCK], 1);
    //printf("blockIdx.x %d: %d\n", blockIdx.x, (h_id / UCB_PER_BLOCK) * (2 * UCB_PER_BLOCK) + (blockIdx.x % 2) * UCB_PER_BLOCK + h_id % UCB_PER_BLOCK);
    //d_trial[(h_id / UCB_PER_BLOCK) * (2 * UCB_PER_BLOCK) + ((blockIdx.x + 1) % 2) * UCB_PER_BLOCK + h_id % UCB_PER_BLOCK] += 1; //0<->1
    if (unfix == 0) {
      if (minE < s_BeforeE) {
  	d_totalreward[(h_id / UCB_PER_BLOCK) * (2 * UCB_PER_BLOCK) + (blockIdx.x % 2) * UCB_PER_BLOCK + h_id % UCB_PER_BLOCK] += 1.0;
      } else if (minE == s_BeforeE) {
  	d_totalreward[(h_id / UCB_PER_BLOCK) * (2 * UCB_PER_BLOCK) + (blockIdx.x % 2) * UCB_PER_BLOCK + h_id % UCB_PER_BLOCK] += 0.5;
  	//d_totalreward[(h_id / UCB_PER_BLOCK) * (2 * UCB_PER_BLOCK) + ((blockIdx.x + 1) % 2) * UCB_PER_BLOCK + h_id % UCB_PER_BLOCK] += 0.5;//0<->1
      } else {
  	//d_totalreward[(h_id / UCB_PER_BLOCK) * (2 * UCB_PER_BLOCK) + ((blockIdx.x + 1) % 2) * UCB_PER_BLOCK + h_id % UCB_PER_BLOCK] += 1.0;//0<->1
      }
    }
  }
  __syncthreads();
  __threadfence_block();
  __threadfence();

  //store fixed bit
  if (threadIdx.x == 0) {
    d_fixedbit[blockIdx.x] = h_best;
  }
  __syncthreads();

  d_BestX[blockIdx.x * N_THREADS + threadIdx.x] = BestX;
  for (int i = 0; i < BIT_PER_THREAD; i++) {
    d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i] = BestDeltaE[i];
  }
  if (threadIdx.x == 0) {
    d_BestE[blockIdx.x] = minE;
  }

  if (threadIdx.x == 0) {
    atomicAdd(d_flips, flips);
    //printf("%d final %lld best %lld\n", *d_depth, s_CurrentE, minE);
  }

  //store max UCB
  maxucb = -FLT_MAX;
  for (int k = 0 ; k < BIT_PER_THREAD; k++) {
    if (threadIdx.x + N_THREADS * k >= UCB_PER_BLOCK) continue;
    if (blockIdx.x * UCB_PER_BLOCK + threadIdx.x + N_THREADS * k >= 2 * M) continue;
    if (r_totalreward[k] / r_trial[k] + UCB_C * sqrt(log(total_trial) / r_trial[k]) > maxucb) {
      maxucb = r_totalreward[k] / r_trial[k] + UCB_C * sqrt(log(total_trial) / r_trial[k]);
      f.flipbit = k;
    }
  }
  UCBtmp[threadIdx.x] = maxucb;
  __syncthreads();

  for (int k = N_THREADS / 2; k > 0; k >>= 1) {
    __syncthreads();
    if ((threadIdx.x < k) && (UCBtmp[threadIdx.x] < UCBtmp[threadIdx.x + k])) {
      UCBtmp[threadIdx.x] = UCBtmp[threadIdx.x + k];
    }
  }
  __syncthreads();

  d_maxUCB[blockIdx.x] = (long long int)(UCBtmp[0] * 100000);
  
  return;
}

__global__
void original (const short int* __restrict__ d_W, int* d_DeltaE, long long int *d_BestE, unsigned int *d_BestX, unsigned int *d_flips, const int* __restrict__ d_gpuid, int *d_depth, unsigned int *d_fixedX, unsigned int *d_fixedXV, unsigned int *d_fixedTabu, int *d_fixedbit, int *d_fixedvalue, int *d_tabu, ucb *d_ucb, double *d_ucb_eval, long long int *d_maxUCB) {
  /* ToDo
     consider tree search, etc.  ???
     max_ucb instead of min_block?
  */

  int DeltaE[BIT_PER_THREAD], BestDeltaE[BIT_PER_THREAD];
  unsigned int X, BestX;
  int min;
  unsigned int h, h_id, h_best;
  int total_trial = M + *d_depth;
  float ucb;

  __shared__ long long int s_CurrentE, s_BeforeE;
  __shared__ int DeltaEtmp[N_THREADS];
  __shared__ float UCBtmp[N_THREADS];
  __shared__ int flip;
  __shared__ unsigned int unfix;
  __shared__ unsigned int flipvalue;
  __shared__ unsigned int flips;//for evaluating flips/s
  __shared__ long long int minE;
  struct flipinfo f;

  X = d_BestX[blockIdx.x * N_THREADS + threadIdx.x];

  for (int i = 0; i < BIT_PER_THREAD; i++) {
    DeltaE[i] = (int)d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i];
  }
  __syncthreads();

  h = *d_depth * QUEUE_SIZE * NGPUS + blockIdx.x + *d_gpuid * QUEUE_SIZE;

  if (threadIdx.x == 0) {
    s_CurrentE = d_BestE[blockIdx.x];
    flips = 0;
  }
  __syncthreads();  



  if (threadIdx.x == 0) {
    minE = LLONG_MAX;
    s_BeforeE = s_CurrentE;
  }
  __syncthreads();

  h = ((h >> 16) ^ h) * 0x45d9f3b;
  h = ((h >> 16) ^ h) * 0x45d9f3b;
  h = (h >> 16) ^ h;
  
  // Tabu search
  for (int i = 0; i < SEARCH_STEP; i++) {
    __syncthreads();
    f.flipthread = 0;
    f.flipbit = 0;
    min = INT_MAX >> 10;

    for (int k = 0; k < BIT_PER_THREAD; k++) {
      if ((min > DeltaE[k]) && (d_tabu[blockIdx.x * N + threadIdx.x + N_THREADS * k] <= 0) && (threadIdx.x + N_THREADS * k < M)) {
	min = DeltaE[k];
	f.flipbit = k;	
      }
    }
    DeltaEtmp[threadIdx.x] = (min << 10) + threadIdx.x;
    __syncthreads();

    for (int k = N_THREADS / 2; k > 0; k >>= 1) {
      __syncthreads();
      if ((threadIdx.x < k) && (DeltaEtmp[threadIdx.x] > DeltaEtmp[threadIdx.x + k])) {
	DeltaEtmp[threadIdx.x] = DeltaEtmp[threadIdx.x + k];
      }
    }
    __syncthreads();
    if ((int)threadIdx.x == (int)(DeltaEtmp[0] & 1023)) {
      f.flipthread = -1;
      flip = threadIdx.x + N_THREADS * f.flipbit;
      flipvalue = (X >> f.flipbit) & 1;
    }
    __syncthreads();
    __threadfence_block();

    /* flip */
    for (int k = 0; k < BIT_PER_THREAD; k++) {
      DeltaE[k] += (int)((1 - 2 * (int)(flipvalue ^ (((X >> k) & 1)))) * (int)d_W[flip * N + (threadIdx.x + N_THREADS * k)]);
      if (threadIdx.x + N_THREADS * k == flip) {
	s_CurrentE += DeltaE[k];
	DeltaE[k] = -DeltaE[k];
	X ^= ((unsigned int)1) << k;
	d_tabu[blockIdx.x * N + threadIdx.x + N_THREADS * k] = TABU_SIZE;
	flips++;	    
      } else {
	d_tabu[blockIdx.x * N + threadIdx.x + N_THREADS * k]--;
      }
    }
    __syncthreads();
    __threadfence_block();

    //store best
    if (s_CurrentE < minE) {
      BestX = X;
      h_best = h_id;
      for (int k = 0; k < BIT_PER_THREAD; k++) {
	BestDeltaE[k] = DeltaE[k];
      }
      __syncthreads();
      if (threadIdx.x == 0) {
	minE = s_CurrentE;
      }
    }
    __syncthreads();
  }

  __syncthreads();

  //for eval
  if (threadIdx.x == 0) {
    if (minE < s_BeforeE) {
      d_ucb_eval[blockIdx.x] += 1.0;
    } else if (minE == s_BeforeE) {
      d_ucb_eval[blockIdx.x] += 0.5;
    }
  }
  __syncthreads();
      

  if ((threadIdx.x == 0)) {
    //printf("final %lld best %lld\n", s_CurrentE, minE);
  }

  //store fixed bit
  if (threadIdx.x == 0) {
    d_fixedbit[blockIdx.x] = h_best;
  }
  __syncthreads();

  d_BestX[blockIdx.x * N_THREADS + threadIdx.x] = BestX;
  for (int i = 0; i < BIT_PER_THREAD; i++) {
    d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i] = BestDeltaE[i];
  }
  if (threadIdx.x == 0) {
    d_BestE[blockIdx.x] = minE;
  }

  if (threadIdx.x == 0) {
    atomicAdd(d_flips, flips);
    //printf("%d final %lld best %lld\n", *d_depth, s_CurrentE, minE);
  }

  //store max UCB
  ucb = -FLT_MAX;
  for (int k = 0 ; k < BIT_PER_THREAD; k++) {
    if (threadIdx.x + N_THREADS * k >= UCB_PER_BLOCK) continue;
    if (blockIdx.x * UCB_PER_BLOCK + threadIdx.x + N_THREADS * k >= 2 * M) continue;
    if (d_ucb[blockIdx.x * UCB_PER_BLOCK + threadIdx.x + N_THREADS * k].total_reward / d_ucb[blockIdx.x * UCB_PER_BLOCK + threadIdx.x + N_THREADS * k].trial + UCB_C * sqrt(log(total_trial) / d_ucb[blockIdx.x * UCB_PER_BLOCK + threadIdx.x + N_THREADS * k].trial) > ucb) {
      ucb = d_ucb[blockIdx.x * UCB_PER_BLOCK + threadIdx.x + N_THREADS * k].total_reward / d_ucb[blockIdx.x * UCB_PER_BLOCK + threadIdx.x + N_THREADS * k].trial + UCB_C * sqrt(log(total_trial) / d_ucb[blockIdx.x * UCB_PER_BLOCK + threadIdx.x + N_THREADS * k].trial);
      f.flipbit = k;
    }
  }
  UCBtmp[threadIdx.x] = ucb;
  __syncthreads();

  for (int k = N_THREADS / 2; k > 0; k >>= 1) {
    __syncthreads();
    if ((threadIdx.x < k) && (UCBtmp[threadIdx.x] < UCBtmp[threadIdx.x + k])) {
      UCBtmp[threadIdx.x] = UCBtmp[threadIdx.x + k];
    }
  }
  __syncthreads();

  d_maxUCB[blockIdx.x] = (long long int)(UCBtmp[0] * 100000);
  
  return;
}

__global__
void qubosolver (const short int* __restrict__ d_W, int* d_DeltaE, long long int *d_BestE, unsigned int *d_BestX, unsigned int *d_flips, const int* __restrict__ d_gpuid, int *d_depth, unsigned int *d_fixedX, unsigned int *d_fixedXV, unsigned int *d_fixedTabu, int *d_fixedbit, int *d_tabu) {

  int DeltaE[BIT_PER_THREAD], BestDeltaE[BIT_PER_THREAD];
  unsigned int X, BestX;
  int min;
  unsigned int h;

  __shared__ long long int s_CurrentE;
  __shared__ int DeltaEtmp[N_THREADS];
  __shared__ int flip;
  __shared__ unsigned int unfix;
  __shared__ unsigned int flipvalue;
  __shared__ unsigned int flips;//for evaluating flips/s
  __shared__ long long int minE;
  struct flipinfo f;

  X = d_BestX[blockIdx.x * N_THREADS + threadIdx.x];
  //X = 0;

  for (int i = 0; i < BIT_PER_THREAD; i++) {
    DeltaE[i] = (int)d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i];
  }
  __syncthreads();

  //h = *d_depth * (QUEUE_SIZE / 2) * NGPUS + (blockIdx.x / 2) + *d_gpuid * (QUEUE_SIZE / 2);
  h = *d_depth * QUEUE_SIZE * NGPUS + blockIdx.x + *d_gpuid * QUEUE_SIZE;
  h = ((h >> 16) ^ h) * 0x45d9f3b;
  //h = (((*d_depth + (blockIdx.x / 2)) >> 16) ^ (*d_depth + (blockIdx.x / 2))) * 0x45d9f3b;
  h = ((h >> 16) ^ h) * 0x45d9f3b;
  h = (h >> 16) ^ h;
  //h = h % (M - *d_depth);
  h = h % M;
  if (threadIdx.x == 0) {
    //printf("fix %d\n", h);
  }

  if (threadIdx.x == 0) {
    s_CurrentE = d_BestE[blockIdx.x];
    //s_CurrentE = 0;
    minE = 0;
    flips = 0;

    flipvalue = (blockIdx.x + 1) % 2;
    //flipvalue = 1;
    //flip = *d_depth;
    flip = h;
    if (d_fixedTabu[h] > 0) {
      unfix = 1;
    } else {
      unfix = 0;
    }
  }
  __syncthreads();

  /* straight search */
  for (;;) {
    f.flipthread = 0;
    f.flipbit = 0;
    min = INT_MAX >> 10;
    for (int k = 0; k < BIT_PER_THREAD; k++) {
      //if ((min > DeltaE[k]) && (((d_fixedX[threadIdx.x] >> k) & 1) == 1) && (((d_fixedXV[threadIdx.x] >> k) & 1) != ((X >> k) & 1))) {
      if ((min > DeltaE[k]) && (d_fixedTabu[threadIdx.x + N_THREADS * k] > 0) && (((d_fixedXV[threadIdx.x] >> k) & 1) != ((X >> k) & 1))) {
  	//if ((min > DeltaE[k])) {
  	min = DeltaE[k];
  	f.flipbit = k;
      }
    }
    DeltaEtmp[threadIdx.x] = (min << 10) + threadIdx.x;
    __syncthreads();

    for (int k = N_THREADS / 2; k > 0; k >>= 1) {
      __syncthreads();
      if ((threadIdx.x < k) && (DeltaEtmp[threadIdx.x] > DeltaEtmp[threadIdx.x + k])) {
  	DeltaEtmp[threadIdx.x] = DeltaEtmp[threadIdx.x + k];
      }
    }
    __syncthreads();
    if ((int)threadIdx.x == (int)(DeltaEtmp[0] & 1023)) {
      f.flipthread = -1;
      flip = threadIdx.x + N_THREADS * f.flipbit;
      flipvalue = (X >> f.flipbit) & 1;
    }
    __syncthreads();
    __threadfence_block();
    if (DeltaEtmp[0] == (INT_MAX >> 10) << 10) {
      break;
    }
    /* flip */
    for (int k = 0; k < BIT_PER_THREAD; k++) {
      DeltaE[k] += (int)((1 - 2 * (int)(flipvalue ^ (((X >> k) & 1)))) * (int)d_W[flip * N + (threadIdx.x + N_THREADS * k)]);
      if (threadIdx.x + N_THREADS * k == flip) {
        s_CurrentE += DeltaE[k];
        DeltaE[k] = -DeltaE[k];
        X ^= ((unsigned int)1) << k;
        flips++;
      }
    }
    __syncthreads();
  }
  
  if (threadIdx.x == h % N_THREADS) {
    flipvalue = (blockIdx.x + 1) % 2;
    //flipvalue = 1;
    flip = (X >> (h / N_THREADS)) & 1;
  }
  __syncthreads();
  __threadfence_block();

  /*  flip a fixed bit *d_depth if needed */
  //if (flipvalue == ((d_BestX[blockIdx.x * N_THREADS + (flip % N_THREADS)] >> (flip / N_THREADS)) & 1)) {
  if (flipvalue == flip) {/////
    for (int k = 0; k < BIT_PER_THREAD; k++) {
      DeltaE[k] += (int)((1 - 2 * (int)(flipvalue ^ (((X >> k) & 1)))) * (int)d_W[h * N + (threadIdx.x + N_THREADS * k)]);
      if (threadIdx.x + N_THREADS * k == h) {
      	s_CurrentE += DeltaE[k];
      	DeltaE[k] = -DeltaE[k];
      	X ^= ((unsigned int)1) << k;
      	flips++;
      }
    }
  }
  __syncthreads();
  __threadfence_block();
  
  // Tabu search
  for (int i = 0; i < STEP; i++) {
    __syncthreads();
    f.flipthread = 0;
    f.flipbit = 0;
    min = INT_MAX >> 10;
      
    for (int k = 0; k < BIT_PER_THREAD; k++) {
      if ((min > DeltaE[k]) && ((threadIdx.x + N_THREADS * k != h) || (unfix == 1)) && (d_fixedTabu[threadIdx.x + N_THREADS * k] == 0) && (d_tabu[blockIdx.x * N + threadIdx.x + N_THREADS * k] <= 0) && (threadIdx.x + N_THREADS * k < M)) {
	//if ((min > DeltaE[k]) && ((d_fixedX[(threadIdx.x + N_THREADS * k) % N_THREADS] >> ((threadIdx.x + N_THREADS * k) / N_THREADS)) == 0) && (d_tabu[blockIdx.x * N + threadIdx.x + N_THREADS * k] <= 0) && (threadIdx.x + N_THREADS * k < M)) {
	min = DeltaE[k];
	f.flipbit = k;	
      }
    }
    DeltaEtmp[threadIdx.x] = (min << 10) + threadIdx.x;
    __syncthreads();

    for (int k = N_THREADS / 2; k > 0; k >>= 1) {
      __syncthreads();
      if ((threadIdx.x < k) && (DeltaEtmp[threadIdx.x] > DeltaEtmp[threadIdx.x + k])) {
	DeltaEtmp[threadIdx.x] = DeltaEtmp[threadIdx.x + k];
      }
    }
    __syncthreads();
    if ((int)threadIdx.x == (int)(DeltaEtmp[0] & 1023)) {
      f.flipthread = -1;
      flip = threadIdx.x + N_THREADS * f.flipbit;
      flipvalue = (X >> f.flipbit) & 1;
    }
    __syncthreads();
    __threadfence_block();

    /* flip */
    for (int k = 0; k < BIT_PER_THREAD; k++) {
      DeltaE[k] += (int)((1 - 2 * (int)(flipvalue ^ (((X >> k) & 1)))) * (int)d_W[flip * N + (threadIdx.x + N_THREADS * k)]);
      if (threadIdx.x + N_THREADS * k == flip) {
	s_CurrentE += DeltaE[k];
	DeltaE[k] = -DeltaE[k];
	X ^= ((unsigned int)1) << k;
	d_tabu[blockIdx.x * N + threadIdx.x + N_THREADS * k] = TABU_SIZE;
	flips++;
      } else {
	d_tabu[blockIdx.x * N + threadIdx.x + N_THREADS * k]--;
      }
    }
    __syncthreads();
    __threadfence_block();

    //store best
    if (s_CurrentE < minE) {
      BestX = X;
      for (int k = 0; k < BIT_PER_THREAD; k++) {
	BestDeltaE[k] = DeltaE[k];
      }
      __syncthreads();
      if (threadIdx.x == 0) {
	minE = s_CurrentE;
      }
    }
    __syncthreads();
    
  }

  //store fixed bit
  if (threadIdx.x == 0) {
    d_fixedbit[blockIdx.x] = h;
  }
  __syncthreads();

  d_BestX[blockIdx.x * N_THREADS + threadIdx.x] = BestX;
  for (int i = 0; i < BIT_PER_THREAD; i++) {
    d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i] = BestDeltaE[i];
  }
  if (threadIdx.x == 0) {
    d_BestE[blockIdx.x] = minE;
  }

  if (threadIdx.x == 0) {
    atomicAdd(d_flips, flips);
    if ((threadIdx.x == 0)) {
      //printf("%d final %lld best %lld\n", *d_depth, s_CurrentE, minE);
    }
  }
  
  return;
}

__global__
void max_ucb (long long int *d_minE, long long int *d_BestE, int *d_bestblock, int *d_fixedbit, int *d_fixedvalue, unsigned int *d_fixedX, unsigned int *d_fixedXV, unsigned int *d_fixedTabu, long long int *d_maxUCB, ucb *d_ucb) {
  if (threadIdx.x == 0) {
    atomicMax(d_minE, d_maxUCB[blockIdx.x]);//
  }
  __threadfence();
  if ((threadIdx.x == 0) && (*d_minE == d_maxUCB[blockIdx.x])) {
    atomicExch(d_bestblock, blockIdx.x);
  }
  __syncthreads();
  __threadfence();
  if (blockIdx.x == *d_bestblock) {    
    if (threadIdx.x == 0) {
      //printf("fix %d\n", d_fixedbit[blockIdx.x]);
      d_fixedX[d_fixedbit[blockIdx.x] % N_THREADS] |= ((unsigned int)1 << (d_fixedbit[blockIdx.x] / N_THREADS));
      if (d_fixedTabu[d_fixedbit[blockIdx.x]] > 0) {
	d_fixedTabu[d_fixedbit[blockIdx.x]] = 1;
      } else {
	d_fixedTabu[d_fixedbit[blockIdx.x]] = FIX_TABU + 1;
      }
      if (blockIdx.x % 2 == 1) {
      	d_fixedXV[d_fixedbit[blockIdx.x] % N_THREADS] |= ((unsigned int)1 << (d_fixedbit[blockIdx.x] / N_THREADS));
      } else {
      	d_fixedXV[d_fixedbit[blockIdx.x] % N_THREADS] = ~d_fixedXV[d_fixedbit[blockIdx.x] % N_THREADS];
      	d_fixedXV[d_fixedbit[blockIdx.x] % N_THREADS] |= ((unsigned int)1 << (d_fixedbit[blockIdx.x] / N_THREADS));
      	d_fixedXV[d_fixedbit[blockIdx.x] % N_THREADS] = ~d_fixedXV[d_fixedbit[blockIdx.x] % N_THREADS];
      }

      // add trial
      //d_ucb[blockIdx.x * UCB_PER_BLOCK + d_fixedbit[blockIdx.x]].trial += 1;
      //d_ucb[(d_fixedbit[blockIdx.x] / UCB_PER_BLOCK) * (2 * UCB_PER_BLOCK) + (blockIdx.x % 2) * UCB_PER_BLOCK + d_fixedbit[blockIdx.x] % UCB_PER_BLOCK].trial += 1;
    }
  }
}

__global__
void min_block (long long int *d_minE, long long int *d_BestE, int *d_bestblock, int *d_fixedbit, int *d_fixedvalue, unsigned int *d_fixedX, unsigned int *d_fixedXV, unsigned int *d_fixedTabu) {
  if (threadIdx.x == 0) {
    atomicMin(d_minE, d_BestE[blockIdx.x]);//this makes non-deterministic behavior
  }
  __syncthreads();
  __threadfence();
  if ((threadIdx.x == 0) && (*d_minE == d_BestE[blockIdx.x])) {
    atomicExch(d_bestblock, blockIdx.x);
  }
  __syncthreads();
  __threadfence();

  if (blockIdx.x == *d_bestblock) {
    if (threadIdx.x == 0) {
      printf("block %d is accepted\n", blockIdx.x);
      d_fixedX[d_fixedbit[blockIdx.x] % N_THREADS] |= ((unsigned int)1 << (d_fixedbit[blockIdx.x] / N_THREADS));
      if (d_fixedTabu[d_fixedbit[blockIdx.x]] > 0) {
  	d_fixedTabu[d_fixedbit[blockIdx.x]] = 1;
      } else {
  	d_fixedTabu[d_fixedbit[blockIdx.x]] = FIX_TABU + 1;
      }
      if (blockIdx.x % 2 == 1) {
      	d_fixedXV[d_fixedbit[blockIdx.x] % N_THREADS] |= ((unsigned int)1 << (d_fixedbit[blockIdx.x] / N_THREADS));
      } else {
      	d_fixedXV[d_fixedbit[blockIdx.x] % N_THREADS] = ~d_fixedXV[d_fixedbit[blockIdx.x] % N_THREADS];
      	d_fixedXV[d_fixedbit[blockIdx.x] % N_THREADS] |= ((unsigned int)1 << (d_fixedbit[blockIdx.x] / N_THREADS));
      	d_fixedXV[d_fixedbit[blockIdx.x] % N_THREADS] = ~d_fixedXV[d_fixedbit[blockIdx.x] % N_THREADS];
      }
    }
  }
  __syncthreads();
  __threadfence();
}

__global__
void min_block2 (long long int *d_minE, long long int *d_BestE, int *d_bestblock, int *d_fixedbit, int *d_fixedvalue, unsigned int *d_fixedX, unsigned int *d_fixedXV, unsigned int *d_fixedTabu) {
  __shared__ long long int en[N_THREADS];
  __shared__ int bid[N_THREADS];
  int bestblock;

  if (blockIdx.x == 0) {
    if (threadIdx.x < N_BLOCKS) {
      en[threadIdx.x] = d_BestE[threadIdx.x];
    } else {
      en[threadIdx.x] = 0;
    }
    bid[threadIdx.x] = threadIdx.x;
    __syncthreads();
    for (int k = N_THREADS / 2; k > 0; k >>= 1) {
      __syncthreads();
      if ((threadIdx.x < k) && (en[threadIdx.x] > en[threadIdx.x + k])) {
	en[threadIdx.x] = en[threadIdx.x + k];
	bid[threadIdx.x] = bid[threadIdx.x + k];
      }
    }
    __syncthreads();
    bestblock = bid[0];
    if (threadIdx.x == 0) {
      printf("block %d is accepted\n", bestblock);
      d_fixedX[d_fixedbit[bestblock] % N_THREADS] |= ((unsigned int)1 << (d_fixedbit[bestblock] / N_THREADS));
      if (d_fixedTabu[d_fixedbit[bestblock]] > 0) {
  	d_fixedTabu[d_fixedbit[bestblock]] = 1;
      } else {
  	d_fixedTabu[d_fixedbit[bestblock]] = FIX_TABU + 1;
      }
      if (bestblock % 2 == 1) {
      	d_fixedXV[d_fixedbit[bestblock] % N_THREADS] |= ((unsigned int)1 << (d_fixedbit[bestblock] / N_THREADS));
      } else {
      	d_fixedXV[d_fixedbit[bestblock] % N_THREADS] = ~d_fixedXV[d_fixedbit[bestblock] % N_THREADS];
      	d_fixedXV[d_fixedbit[bestblock] % N_THREADS] |= ((unsigned int)1 << (d_fixedbit[bestblock] / N_THREADS));
      	d_fixedXV[d_fixedbit[bestblock] % N_THREADS] = ~d_fixedXV[d_fixedbit[bestblock] % N_THREADS];
      }
    }
  }
}

__global__
void update_fixedTabu (unsigned int *d_fixedTabu) {
  if (blockIdx.x == 0) {
    for (int k = 0; k < BIT_PER_THREAD; k++) {
      if (d_fixedTabu[threadIdx.x + N_THREADS * k] > 0) {
	d_fixedTabu[threadIdx.x + N_THREADS * k]--;
      }
    }
  }
  __threadfence();
}

__global__
void copy_X2 (long long int *d_BestE, unsigned int *d_BestX, int *d_DeltaE, int *d_bestblock) {
  d_BestX[blockIdx.x * N_THREADS + threadIdx.x] = d_BestX[*d_bestblock * N_THREADS + threadIdx.x];
  for (int i = 0; i < BIT_PER_THREAD; i++) {
    d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i] = d_DeltaE[*d_bestblock * N + threadIdx.x + N_THREADS * i];
  }
  d_BestE[blockIdx.x] = d_BestE[*d_bestblock];
}

__global__
void copy_X (long long int *d_BestE, unsigned int *d_BestX, int *d_DeltaE, unsigned int *d_fixedX, int *d_fixedbit) {
  if ((blockIdx.x % 2) == 1) return;
  if (d_BestE[blockIdx.x] < d_BestE[blockIdx.x + 1]) {
    d_BestX[blockIdx.x * N_THREADS + N_THREADS + threadIdx.x] = d_BestX[blockIdx.x * N_THREADS + threadIdx.x];
    for (int i = 0; i < BIT_PER_THREAD; i++) {
      d_DeltaE[blockIdx.x * N + N + threadIdx.x + N_THREADS * i] = d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i];
    }
    if (threadIdx.x == 0) {
      d_BestE[blockIdx.x  + 1] = d_BestE[blockIdx.x];
      //d_fixedX[d_fixedbit[1] % N_THREADS] |= ((unsigned int)1 << (d_fixedbit[1] / N_THREADS));
    }
  } else {
    d_BestX[blockIdx.x * N_THREADS + threadIdx.x] = d_BestX[blockIdx.x * N_THREADS + N_THREADS + threadIdx.x];
    for (int i = 0; i < BIT_PER_THREAD; i++) {
      d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i] = d_DeltaE[blockIdx.x * N + N + threadIdx.x + N_THREADS * i];
    }
    if (threadIdx.x == 0) {
      d_BestE[blockIdx.x] = d_BestE[blockIdx.x + 1];
      //d_fixedX[d_fixedbit[0] % N_THREADS] |= ((unsigned int)1 << (d_fixedbit[0] / N_THREADS));
    }
  }
}
