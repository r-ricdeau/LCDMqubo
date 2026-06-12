__global__
void print_th (int *d_btth) {
  if (blockIdx.x + threadIdx.x == 0) {
    printf("%d ", d_btth[0]);
    printf("\n");
  }
}

__global__
void print_chaos (short int *d_chaos) {
  if ((blockIdx.x == 0) && (threadIdx.x == 0)) {
    for (int i = 0; i < CHAOS_SIZE; i++) {
      printf("%d\n", d_chaos[i]);
    }    
  }
}

__global__
void init_btree (int *d_btth, int *d_bttrial0, int *d_bttrial1, float *d_btreward0, float *d_btreward1) {
  for (int i = 0; i < BIT_PER_THREAD; i++) {
    d_btth[blockIdx.x * N + threadIdx.x + N_THREADS * i] = 0;
    d_bttrial0[blockIdx.x * N + threadIdx.x + N_THREADS * i] = 1;
    d_bttrial1[blockIdx.x * N + threadIdx.x + N_THREADS * i] = 1;
    d_btreward0[blockIdx.x * N + threadIdx.x + N_THREADS * i] = 0.5;
    d_btreward1[blockIdx.x * N + threadIdx.x + N_THREADS * i] = 0.5;
  }
  __syncthreads();
  return;
}

__global__
void init_th (int *d_btth, int *d_bttrial0, int *d_bttrial1, float *d_btreward0, float *d_btreward1, int *d_updated, int *d_count_same) {
  if ((d_updated[blockIdx.x] == 1)) {
    for (int i = 0; i < BIT_PER_THREAD; i++) {
      d_btth[blockIdx.x * N + threadIdx.x + N_THREADS * i] *= 0.5;
    }
  } else if (d_updated[blockIdx.x] == 3) {
    for (int i = 0; i < BIT_PER_THREAD; i++) {
      d_bttrial0[blockIdx.x * N + threadIdx.x + N_THREADS * i] = 1;
      d_bttrial1[blockIdx.x * N + threadIdx.x + N_THREADS * i] = 1;
      d_btreward0[blockIdx.x * N + threadIdx.x + N_THREADS * i] = 0.5;
      d_btreward1[blockIdx.x * N + threadIdx.x + N_THREADS * i] = 0.5;
      d_btth[blockIdx.x * N + threadIdx.x + N_THREADS * i] *= 0.1;
    }
  }
  return;
}

__global__
void qubosolver2 (const int* __restrict__ d_Q, const short int* __restrict__ d_W, int* d_DeltaE, int* d_OldDeltaE, long long int *d_BestE, long long int *d_BestE_before, unsigned int *d_BestX, unsigned int *d_flips, const int* __restrict__ d_gpuid, int *d_depth, short int *d_chaos, int *d_btth, int *d_bttrial0, int *d_bttrial1, float *d_btreward0, float *d_btreward1, int *d_hid, int *d_updated, long long int *d_TruthE, int *d_count_same, int *d_lag) {

  int DeltaE[BIT_PER_THREAD], BestDeltaE[BIT_PER_THREAD];
  unsigned int X, BestX;
  int min;
  unsigned int h_id[BIT_PER_THREAD];

  __shared__ long long int s_CurrentE;
  __shared__ int DeltaEtmp[N_THREADS];
  __shared__ int flip;
  __shared__ unsigned int flipvalue;
  __shared__ unsigned int flips;//for evaluating flips/s
  __shared__ long long int minE;
  struct flipinfo f;

  X = d_BestX[blockIdx.x * N_THREADS + threadIdx.x];
  //X = 0;

  for (int i = 0; i < BIT_PER_THREAD; i++) {
    DeltaE[i] = (int)d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i];
    d_OldDeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i] = DeltaE[i];
    //DeltaE[i] = d_Q[threadIdx.x + N_THREADS * i];
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    s_CurrentE = d_BestE[blockIdx.x];
    //s_CurrentE = 0;
    flips = 0;
  }
  __syncthreads();  

  if (threadIdx.x == 0) {
    minE = LLONG_MAX;
  }
  __syncthreads();

  /* determine h_id (slot machine) */
  for (int k = 0; k < BIT_PER_THREAD; k++) {
    h_id[k] = 0;

    if (d_chaos[*d_depth * *d_lag * BIT_PER_LCDM + blockIdx.x + (threadIdx.x + N_THREADS * k) * *d_lag] < d_btth[blockIdx.x * N + (threadIdx.x + N_THREADS * k)]) {//todo
      //0      
    } else {
      //1
      h_id[k] = 1;
    }
    __syncthreads();
  }

  //bit: threadIdx.x + N_THREADS * k           
  __syncthreads();
  __threadfence_block();

  /* straight search */
  for (;;) {
    f.flipthread = 0;
    f.flipbit = 0;
    min = INT_MAX >> 10;
    for (int k = 0; k < BIT_PER_THREAD; k++) {
      if ((min > DeltaE[k]) && (((h_id[k] == 0) && (((X >> k) & 1) == 1)) || ((h_id[k] == 1) && (((X >> k) & 1) == 0)))) {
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
	d_OldDeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * k] = -d_OldDeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * k];
  	X ^= ((unsigned int)1) << k;
  	flips++;
      }
    }
    __syncthreads();
  }
  __syncthreads();
  __threadfence_block();


  if (threadIdx.x == 0) {
    d_BestE_before[blockIdx.x] = s_CurrentE;
  }
  __syncthreads();

  /* go to a local optimal solution */
  for (;;) {
    __syncthreads();
    f.flipthread = 0;
    f.flipbit = 0;
    min = INT_MAX >> 10;

    for (int k = 0; k < BIT_PER_THREAD; k++) {
      if ((min > DeltaE[k]) && (threadIdx.x + N_THREADS * k< M)) {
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
    if ((DeltaEtmp[0] >> 10) < 0) {
      for (int k = 0; k < BIT_PER_THREAD; k++) {
	DeltaE[k] += (int)((1 - 2 * (int)(flipvalue ^ (((X >> k) & 1)))) * (int)d_W[flip * N + (threadIdx.x + N_THREADS * k)]);
	if (threadIdx.x + N_THREADS * k == flip) {
	  s_CurrentE += DeltaE[k];
	  DeltaE[k] = -DeltaE[k];
	  X ^= ((unsigned int)1) << k;
	  flips++;	    
	}
      }
    }
    __syncthreads();
    __threadfence_block();
    
    //store best
    if (s_CurrentE <= minE) {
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

    if ((DeltaEtmp[0] >> 10) >= 0) break;
  }

  /* update best if the best solution is found*/
  //if (s_CurrentE < d_BestE[blockIdx.x]) {
  if (s_CurrentE < d_TruthE[blockIdx.x]) {
  //if (minE < d_BestE[blockIdx.x]) {
  //if (minE <= d_BestE[blockIdx.x]) {
    BestX = X;
    for (int k = 0; k < BIT_PER_THREAD; k++) {
      BestDeltaE[k] = DeltaE[k];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      minE = s_CurrentE;
      d_updated[blockIdx.x] = 1;
      d_count_same[blockIdx.x] = 0;
      // if (blockIdx.x == 0) {
      // 	printf("update %lld -> %lld (%lld) %d\n", d_TruthE[blockIdx.x], s_CurrentE, minE, *d_depth);
      // }
    }
    d_BestX[blockIdx.x * N_THREADS + threadIdx.x] = BestX;
    for (int i = 0; i < BIT_PER_THREAD; i++) {
      d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i] = BestDeltaE[i];
    }
    if (threadIdx.x == 0) {
      d_BestE[blockIdx.x] = s_CurrentE;    
    }    
    //} else if (s_CurrentE == d_BestE[blockIdx.x]) {
  } else if (s_CurrentE == d_TruthE[blockIdx.x]) {
     if (threadIdx.x == 0) {
       d_updated[blockIdx.x] = 2;
       d_count_same[blockIdx.x] += 1;
       if (blockIdx.x == 0) {
	 //printf("update %lld -> %lld (%lld)\n", d_TruthE[blockIdx.x], s_CurrentE, minE);
       }
     }
  } else {
    if (threadIdx.x == 0) {
      d_updated[blockIdx.x] = 0;
      //d_count_same[blockIdx.x] += 1;
      if (blockIdx.x == 0) {
	//printf("not update %lld -> %lld (%lld)\n", d_TruthE[blockIdx.x], s_CurrentE, minE);
      }
    }
  }
  __syncthreads();

}

__global__
void update2 (short int *d_chaos, int *d_depth, int *d_btth, int *d_bttrial0, int *d_bttrial1, float *d_btreward0, float *d_btreward1, long long int *d_BestE, long long int *d_thE, unsigned int *d_BestX, int* d_DeltaE, int *d_bestblock, int *d_updated, unsigned int *d_TruthX, int *d_trial4cdr, int *d_reward4cdr, int *d_lag) {
  int trial0, trial1, trial4cdr = 0, reward4cdr = 0;
  float reward0, reward1;
  float omega;
  float newth;

  for (int k = 0; k < BIT_PER_THREAD; k++) {
    if (threadIdx.x + N_THREADS * k >= M) break;

    trial0 = d_bttrial0[blockIdx.x * N + (threadIdx.x + N_THREADS * k)];
    trial1 = d_bttrial1[blockIdx.x * N + (threadIdx.x + N_THREADS * k)];
    reward0 = d_btreward0[blockIdx.x * N + (threadIdx.x + N_THREADS * k)];
    reward1 = d_btreward1[blockIdx.x * N + (threadIdx.x + N_THREADS * k)];

    omega = (reward0 / (float)trial0 + reward1 / (float)trial1) / (2.0 - (reward0 / (float)trial0 + reward1 / (float)trial1));
    newth = (double)d_btth[blockIdx.x * N + (threadIdx.x + N_THREADS * k)];
    newth *= FORGET_RATE;

    if (d_chaos[*d_depth * *d_lag * BIT_PER_LCDM + blockIdx.x + (threadIdx.x + N_THREADS * k) * *d_lag] < d_btth[blockIdx.x * N + (threadIdx.x + N_THREADS * k)]) {//todo
      //0
      trial0 += 1;
      trial4cdr += 1;
      if (((d_TruthX[blockIdx.x * N_THREADS + threadIdx.x] >> k) & 1) == 0) {
	reward0 += 1;
	reward4cdr += 1;
	newth += TH_DELTA;
      } else {
	newth -= omega;
      }
    } else {
      //1
      trial1 += 1;
      trial4cdr += 1;
      if (((d_TruthX[blockIdx.x * N_THREADS + threadIdx.x] >> k) & 1) == 1) {
	reward1 += 1;
	reward4cdr += 1;
	newth -= TH_DELTA;
      } else {
	newth += omega;
      }
    }

    if (newth > 0) newth += 0.5;
    else if (newth < 0) newth -= 0.5;

    atomicExch(&d_btth[blockIdx.x * N + (threadIdx.x + N_THREADS * k)], (int)newth);
    atomicExch(&d_btreward0[blockIdx.x * N + (threadIdx.x + N_THREADS * k)], reward0);
    atomicExch(&d_btreward1[blockIdx.x * N + (threadIdx.x + N_THREADS * k)], reward1);
    atomicExch(&d_bttrial0[blockIdx.x * N + (threadIdx.x + N_THREADS * k)], trial0);
    atomicExch(&d_bttrial1[blockIdx.x * N + (threadIdx.x + N_THREADS * k)], trial1);

  }
  __syncthreads();
  //if (threadIdx.x == 0) {
  atomicAdd(&d_trial4cdr[blockIdx.x], trial4cdr);
  atomicAdd(&d_reward4cdr[blockIdx.x], reward4cdr);
  //}
  __syncthreads();
  __threadfence();
}

__global__
void qubosolver2_3 (long long int *d_BestE, long long int *d_BestE_before) {
  if (threadIdx.x == 0) {
    d_BestE_before[blockIdx.x] = d_BestE[blockIdx.x];
  }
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
void copy_X (long long int *d_BestE, unsigned int *d_BestX, int *d_DeltaE) {
  if ((blockIdx.x % 2) == 1) return;
  if (d_BestE[blockIdx.x] < d_BestE[blockIdx.x + 1]) {
    atomicExch(&d_BestX[blockIdx.x * N_THREADS + N_THREADS + threadIdx.x], d_BestX[blockIdx.x * N_THREADS + threadIdx.x]);
    for (int i = 0; i < BIT_PER_THREAD; i++) {
      atomicExch(&d_DeltaE[blockIdx.x * N + N + threadIdx.x + N_THREADS * i], d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i]);
    }
    if (threadIdx.x == 0) {
      d_BestE[blockIdx.x  + 1] = d_BestE[blockIdx.x];
    }
  } else {
    atomicExch(&d_BestX[blockIdx.x * N_THREADS + threadIdx.x], d_BestX[blockIdx.x * N_THREADS + N_THREADS + threadIdx.x]);
    for (int i = 0; i < BIT_PER_THREAD; i++) {
      atomicExch(&d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i], d_DeltaE[blockIdx.x * N + N + threadIdx.x + N_THREADS * i]);
    }
    if (threadIdx.x == 0) {
      d_BestE[blockIdx.x] = d_BestE[blockIdx.x + 1];
    }
  }
}

__global__
void set_ground_truth (unsigned int *d_TruthX, unsigned int *d_BestX, int *d_updated, long long int *d_BestE, long long int *d_TruthE, int *d_count_same) {
  if (d_updated[blockIdx.x] == 1) {
    d_TruthX[blockIdx.x * N_THREADS + threadIdx.x] = d_BestX[blockIdx.x * N_THREADS + threadIdx.x];
    if (threadIdx.x == 0) {
      d_TruthE[blockIdx.x] = d_BestE[blockIdx.x];
    }
    if (threadIdx.x == 0) d_TruthE[blockIdx.x] *= REDUCTION_RATE; //forget///////added
    //if (threadIdx.x == 0) d_TruthE[blockIdx.x] += 1; //forget
  } else if (d_updated[blockIdx.x] == 3) {
    //d_TruthX[blockIdx.x * N_THREADS + threadIdx.x] = ~d_TruthX[blockIdx.x * N_THREADS + threadIdx.x];
    if (threadIdx.x == 0) d_TruthE[blockIdx.x] = 0;
    //if (threadIdx.x == 0) d_TruthE[blockIdx.x] *= 0.999;
  }
}

__global__
void init_cdr (int *d_trial4cdr, int *d_reward4cdr) {
  if (threadIdx.x == 0) {
    d_trial4cdr[blockIdx.x] = 0;
    d_reward4cdr[blockIdx.x] = 0;
  }
}
