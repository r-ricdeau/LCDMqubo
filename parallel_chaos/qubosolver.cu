__global__
void print_th (int *d_btth) {
  if (blockIdx.x + threadIdx.x == 0) {
    for (int i = 0; i < BTREE_SIZE; i++) {
      printf("%d ", d_btth[i]);
    }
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
  for (int i = 0; i < BIT_PER_THREAD * BTREE_SIZE; i++) {
    d_btth[blockIdx.x * BTREE_SIZE * M + threadIdx.x + N_THREADS * i] = 0;
    d_bttrial0[blockIdx.x * BTREE_SIZE * M + threadIdx.x + N_THREADS * i] = 1;
    d_bttrial1[blockIdx.x * BTREE_SIZE * M + threadIdx.x + N_THREADS * i] = 1;
    d_btreward0[blockIdx.x * BTREE_SIZE * M + threadIdx.x + N_THREADS * i] = 0.5;
    d_btreward1[blockIdx.x * BTREE_SIZE * M + threadIdx.x + N_THREADS * i] = 0.5;
  }
  __syncthreads();
  return;
}

__global__
void init_th (int *d_btth) {

  for (int i = 0; i < BIT_PER_THREAD; i++) {
    if (threadIdx.x + N_THREADS * i < BTREE_SIZE) {
      d_btth[blockIdx.x * BTREE_SIZE + threadIdx.x + N_THREADS * i] = 0;
    }
  }
  return;
}

__global__
void qubosolver2 (const int* __restrict__ d_Q, const short int* __restrict__ d_W, int* d_DeltaE, long long int *d_BestE, long long int *d_BestE_before, unsigned int *d_BestX, unsigned int *d_flips, const int* __restrict__ d_gpuid, int *d_depth, int *d_tabu, short int *d_chaos, int *d_btth, int *d_bttrial0, int *d_bttrial1, float *d_btreward0, float *d_btreward1, int *d_hid) {

  int DeltaE[BIT_PER_THREAD], BestDeltaE[BIT_PER_THREAD];
  unsigned int X, BestX;
  int min;
  unsigned int h_id[BIT_PER_THREAD];

  __shared__ long long int s_CurrentE, s_BeforeE;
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

  /* determine h_id (slot machine) with btree FOR EACH BIT */
  for (int k = 0; k < BIT_PER_THREAD; k++) {
    int treeIdx = 0;
    h_id[k] = 0;
    for (int i = 0; i < LOG_BTREE_SIZE; i++) {
      if (d_chaos[*d_depth * INTER_DECISION_SAMPLING_INTERVAL + i * INTER_BIT_SAMPLING_INTERVAL + blockIdx.x + threadIdx.x + N_THREADS * k] < d_btth[blockIdx.x * M * BTREE_SIZE + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx + ((X >> k) & 1)]) {
  	//0      
  	atomicAdd(&d_bttrial0[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx + ((X >> k) & 1)], 1);
  	treeIdx += treeIdx + 1;
      } else {
  	//1
	atomicAdd(&d_bttrial1[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx + ((X >> k) & 1)], 1);
  	h_id[k] |= (1 << (LOG_BTREE_SIZE - i - 1));
  	treeIdx += treeIdx + 2;
      }
      __syncthreads();
    }
  }

  //slot machine: h_id[k] 0: fixed to 0, 1: fixed to 1, 2: un-fixed, 3: fixed to current value.
  //bit: threadIdx.x + N_THREADS * k
           
  if (threadIdx.x == 0) {
    //flip = h_id;
    s_BeforeE = s_CurrentE;
  }
  __syncthreads();     
  
  // if (threadIdx.x == h_id % N_THREADS) {
  //   flip = (X >> (h_id / N_THREADS)) & 1;
  //   if (h_id[k] == 0) {
  //     flipvalue = 1;//???
  //   } else if (h_id[k] == 1) {
  //     flipvalue = 0;
  //   } else if (h_id[k] == 2) {
  //     flipvalue = flip;
  //   }    
  // }
  __syncthreads();
  __threadfence_block();

  /* straight search */
  // for (;;) {
  //   f.flipthread = 0;
  //   f.flipbit = 0;
  //   min = INT_MAX >> 10;
  //   for (int k = 0; k < BIT_PER_THREAD; k++) {
  //     if ((min > DeltaE[k]) && (h_id[k] == 0) && (threadIdx.x + N_THREADS * k < M)) {
  // 	min = DeltaE[k];
  // 	f.flipbit = k;
  //     }
  //   }
  //   DeltaEtmp[threadIdx.x] = (min << 10) + threadIdx.x;
  //   __syncthreads();

  //   for (int k = N_THREADS / 2; k > 0; k >>= 1) {
  //     __syncthreads();
  //     if ((threadIdx.x < k) && (DeltaEtmp[threadIdx.x] > DeltaEtmp[threadIdx.x + k])) {
  // 	DeltaEtmp[threadIdx.x] = DeltaEtmp[threadIdx.x + k];
  //     }
  //   }
  //   __syncthreads();
  //   if ((int)threadIdx.x == (int)(DeltaEtmp[0] & 1023)) {
  //     f.flipthread = -1;
  //     flip = threadIdx.x + N_THREADS * f.flipbit;
  //     flipvalue = (X >> f.flipbit) & 1;
  //   }
  //   __syncthreads();
  //   __threadfence_block();
  //   if (DeltaEtmp[0] == (INT_MAX >> 10) << 10) {
  //     break;
  //   }
  //   /* flip */
  //   for (int k = 0; k < BIT_PER_THREAD; k++) {
  //     DeltaE[k] += (int)((1 - 2 * (int)(flipvalue ^ (((X >> k) & 1)))) * (int)d_W[flip * N + (threadIdx.x + N_THREADS * k)]);
  //     if (threadIdx.x + N_THREADS * k == flip) {
  // 	s_CurrentE += DeltaE[k];
  // 	DeltaE[k] = -DeltaE[k];
  // 	X ^= ((unsigned int)1) << k;
  // 	flips++;
  // 	h_id[k] = 1;
  //     }
  //   }
  //   __syncthreads();
  //   /* store best */
  //   if (s_CurrentE < minE) {
  //     BestX = X;
  //     for (int k = 0; k < BIT_PER_THREAD; k++) {
  //   	BestDeltaE[k] = DeltaE[k];
  //     }
  //     __syncthreads();
  //     if (threadIdx.x == 0) {
  //   	minE = s_CurrentE;
  //     }
  //   }
  //   __syncthreads();
  // }
  // __syncthreads();
  // __threadfence_block();
  
  // Tabu search
  for (int i = 0; i < SEARCH_STEP; i++) {
    __syncthreads();
    f.flipthread = 0;
    f.flipbit = 0;
    min = INT_MAX >> 10;

    for (int k = 0; k < BIT_PER_THREAD; k++) {
      if ((min > DeltaE[k]) && (d_tabu[blockIdx.x * N + threadIdx.x + N_THREADS * k] <= 0) && (threadIdx.x + N_THREADS * k < M) && (h_id[k] == 0)) {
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
  	atomicExch(&d_tabu[blockIdx.x * N + threadIdx.x + N_THREADS * k], TABU_SIZE);
  	flips++;
      } else {
  	atomicSub(&d_tabu[blockIdx.x * N + threadIdx.x + N_THREADS * k], 1);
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
  __syncthreads();


  /* go to a local optimal solution */
  // X = BestX;
  // for (int k = 0; k < BIT_PER_THREAD; k++) {
  //   DeltaE[k] = BestDeltaE[k];
  // }
  // if (threadIdx.x == 0) {
  //   s_CurrentE = minE;    
  // }
  // __syncthreads();
  
  // for (;;) {
  //   __syncthreads();
  //   f.flipthread = 0;
  //   f.flipbit = 0;
  //   min = INT_MAX >> 10;

  //   for (int k = 0; k < BIT_PER_THREAD; k++) {
  //     if ((min > DeltaE[k]) && (threadIdx.x + N_THREADS * k < M)) {
  // 	min = DeltaE[k];
  // 	f.flipbit = k;	
  //     }
  //   }
  //   DeltaEtmp[threadIdx.x] = (min << 10) + threadIdx.x;
  //   __syncthreads();

  //   for (int k = N_THREADS / 2; k > 0; k >>= 1) {
  //     __syncthreads();
  //     if ((threadIdx.x < k) && (DeltaEtmp[threadIdx.x] > DeltaEtmp[threadIdx.x + k])) {
  // 	DeltaEtmp[threadIdx.x] = DeltaEtmp[threadIdx.x + k];
  //     }
  //   }
  //   __syncthreads();
  //   if ((int)threadIdx.x == (int)(DeltaEtmp[0] & 1023)) {
  //     f.flipthread = -1;
  //     flip = threadIdx.x + N_THREADS * f.flipbit;
  //     flipvalue = (X >> f.flipbit) & 1;
  //   }
  //   __syncthreads();
  //   __threadfence_block();

  //   /* flip */
  //   if ((DeltaEtmp[0] >> 10) < 0) {
  //     for (int k = 0; k < BIT_PER_THREAD; k++) {
  // 	DeltaE[k] += (int)((1 - 2 * (int)(flipvalue ^ (((X >> k) & 1)))) * (int)d_W[flip * N + (threadIdx.x + N_THREADS * k)]);
  // 	if (threadIdx.x + N_THREADS * k == flip) {
  // 	  s_CurrentE += DeltaE[k];
  // 	  DeltaE[k] = -DeltaE[k];
  // 	  X ^= ((unsigned int)1) << k;
  // 	  atomicExch(&d_tabu[blockIdx.x * N + threadIdx.x + N_THREADS * k], TABU_SIZE);
  // 	  flips++;	    
  // 	} else {
  // 	  atomicSub(&d_tabu[blockIdx.x * N + threadIdx.x + N_THREADS * k], 1);
  // 	}
  //     }
  //   }
  //   __syncthreads();
  //   __threadfence_block();

  //   //store best
  //   if (s_CurrentE < minE) {
  //     BestX = X;
  //     for (int k = 0; k < BIT_PER_THREAD; k++) {
  // 	BestDeltaE[k] = DeltaE[k];
  //     }
  //     __syncthreads();
  //     if (threadIdx.x == 0) {
  // 	minE = s_CurrentE;
  //     }
  //   }
  //   __syncthreads();

  //   if ((DeltaEtmp[0] >> 10) >= 0) break;
  // }


  /* update reward etc. */
  /* compare minE and s_BeforeE? */

  // int trial0, trial1, th;
  // float reward0, reward1;
  // float omega;
  // float newth;
  
  // for (int k = 0; k < BIT_PER_THREAD; k++) {
  //   int treeIdx = 0, treeIdx_before;
  //   if (threadIdx.x + N_THREADS * k >= M) break;
  //   for (int i = 0; i < LOG_BTREE_SIZE; i++) {

  //     treeIdx_before = treeIdx;
  //     trial0 = d_bttrial0[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx + ((X >> k) & 1)];
  //     trial1 = d_bttrial1[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx + ((X >> k) & 1)];
  //     reward0 = d_btreward0[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx + ((X >> k) & 1)];
  //     reward1 = d_btreward1[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx + ((X >> k) & 1)];

  //     omega = (reward0 / (float)trial0 + reward1 / (float)trial1) / (2.0 - (reward0 / (float)trial0 + reward1 / (float)trial1));
  //     newth = (double)d_btth[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx + ((X >> k) & 1)];
	
  //     if (h_id[k] & (1 << (LOG_BTREE_SIZE - i - 1)) == 0) {
  // 	//0
  // 	if (minE < s_BeforeE) {
  // 	  //atomicAdd(&d_btreward0[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx + ((X >> k) & 1)], 1);
  // 	  reward0 += 1;
  // 	  newth *= FORGET_RATE;
  // 	  newth += TH_DELTA;
  // 	} else {
  // 	  newth *= FORGET_RATE;
  // 	  newth -= omega;
  // 	}
  // 	treeIdx += treeIdx + 1;
  //     } else {
  // 	//1
  // 	if (minE < s_BeforeE) {
  // 	  //atomicAdd(&d_btreward1[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx + ((X >> k) & 1)], 1);
  // 	  reward1 += 1;
  // 	  newth *= FORGET_RATE;
  // 	  newth -= TH_DELTA;
  // 	} else {
  // 	  newth *= FORGET_RATE;
  // 	  newth += omega;
  // 	}
  // 	treeIdx += treeIdx + 2;
  //     }

  //     atomicExch(&d_btth[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx_before + ((X >> k) & 1)], newth);
  //     atomicExch(&d_btreward0[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx_before + ((X >> k) & 1)], reward0);
  //     atomicExch(&d_btreward1[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx_before + ((X >> k) & 1)], reward1);
  //     if (threadIdx.x + blockIdx.x + i == 0) printf("%d %d %f %f %f %f %d\n", trial0, trial1, reward0, reward1, omega, newth, h_id[k]);
  //   }
  // }
  // __syncthreads();
  // __threadfence();
  /* end */

  d_BestX[blockIdx.x * N_THREADS + threadIdx.x] = BestX;
  for (int i = 0; i < BIT_PER_THREAD; i++) {
    d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i] = BestDeltaE[i];
  }
  if (threadIdx.x == 0) {
    d_BestE[blockIdx.x] = minE;
  }  
}

__global__
void update (short int *d_chaos, int *d_depth, int *d_btth, int *d_bttrial0, int *d_bttrial1, float *d_btreward0, float *d_btreward1, long long int *d_BestE, long long int *d_thE, unsigned int *d_BestX) {
  int trial0, trial1;
  float reward0, reward1;
  float omega;
  float newth;
  unsigned int X = d_BestX[blockIdx.x * N_THREADS + threadIdx.x];
  
  for (int k = 0; k < BIT_PER_THREAD; k++) {
    int treeIdx = 0, treeIdx_before;
    if (threadIdx.x + N_THREADS * k >= M) break;
    for (int i = 0; i < LOG_BTREE_SIZE; i++) {

      treeIdx_before = treeIdx;
      trial0 = d_bttrial0[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx + ((X >> k) & 1)];
      trial1 = d_bttrial1[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx + ((X >> k) & 1)];
      reward0 = d_btreward0[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx + ((X >> k) & 1)];
      reward1 = d_btreward1[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx + ((X >> k) & 1)];

      omega = (reward0 / (float)trial0 + reward1 / (float)trial1) / (2.0 - (reward0 / (float)trial0 + reward1 / (float)trial1));
      newth = (double)d_btth[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx];
      newth *= FORGET_RATE;
	
      if (d_chaos[*d_depth * INTER_DECISION_SAMPLING_INTERVAL + i * INTER_BIT_SAMPLING_INTERVAL + blockIdx.x + threadIdx.x + N_THREADS * k] < d_btth[blockIdx.x * M * BTREE_SIZE + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx + ((X >> k) & 1)]) {
  	//0
	if (d_BestE[blockIdx.x] < d_thE[0] + (d_thE[1] - d_thE[0]) / 2.0) {
	  //reward0 += 1;
	  reward0 += ((float)d_thE[1] - (float)d_BestE[blockIdx.x]) / ((float)d_thE[1] - (float)d_thE[0]);
  	  newth += TH_DELTA;
  	} else {
  	  newth -= omega;
  	}
  	treeIdx += treeIdx + 1;
      } else {
  	//1
 	if (d_BestE[blockIdx.x] < d_thE[0] + (d_thE[1] - d_thE[0]) / 2.0) {
	  reward1 += ((float)d_thE[1] - (float)d_BestE[blockIdx.x]) / ((float)d_thE[1] - (float)d_thE[0]);
  	  newth -= TH_DELTA;
  	} else {
  	  newth += omega;
  	}
  	treeIdx += treeIdx + 2;
      }

      if (newth > 0) newth += 0.5;
      else if (newth < 0) newth -= 0.5;

      atomicExch(&d_btth[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx_before + ((X >> k) & 1)], (int)newth);
      atomicExch(&d_btreward0[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx_before + ((X >> k) & 1)], reward0);
      atomicExch(&d_btreward1[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx_before + ((X >> k) & 1)], reward1);
      if (threadIdx.x + blockIdx.x + i == 0) printf("%d %d %f %f %f %f %d\n", trial0, trial1, reward0, reward1, omega, newth, d_btth[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + treeIdx_before + ((X >> k) & 1)]);
    }
  }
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
void copy_th (int *d_btth, int *d_bttrial0, int *d_bttrial1, float *d_btreward0, float *d_btreward1, int *d_bestblock) {
  if (blockIdx.x == *d_bestblock) return;
  for (int k = 0; k < BIT_PER_THREAD; k++) {
    if (threadIdx.x + N_THREADS * k >= M) break;
    for (int i = 0; i < BTREE_SIZE; i++) {
      d_btth[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + i] = d_btth[*d_bestblock * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + i];
      d_bttrial0[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + i] = d_bttrial0[*d_bestblock * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + i];
      d_bttrial1[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + i] = d_bttrial1[*d_bestblock * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + i];
      d_btreward0[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + i] = d_btreward0[*d_bestblock * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + i];
      d_btreward1[blockIdx.x * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + i] = d_btreward1[*d_bestblock * BTREE_SIZE * M + (threadIdx.x + N_THREADS * k) * BTREE_SIZE + i];
    }
  }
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
