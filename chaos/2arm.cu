__global__
void init_btree (int *d_btth, int *d_bttrial0, int *d_bttrial1, float *d_btreward0, float *d_btreward1) {

  if (blockIdx.x != 0) return;
  for (int i = 0; i < BIT_PER_THREAD * 2; i++) {
    if (threadIdx.x + N_THREADS * i < BTREE_SIZE) {
      d_btth[threadIdx.x + N_THREADS * i] = 0;
      d_bttrial0[threadIdx.x + N_THREADS * i] = 1;
      d_bttrial1[threadIdx.x + N_THREADS * i] = 1;
      d_btreward0[threadIdx.x + N_THREADS * i] = 0.5;
      d_btreward1[threadIdx.x + N_THREADS * i] = 0.5;
    }
  }
  return;
}

__global__
void qubosolver2 (const int* __restrict__ d_Q, const short int* __restrict__ d_W, int* d_DeltaE, long long int *d_BestE, unsigned int *d_BestX, unsigned int *d_flips, const int* __restrict__ d_gpuid, int *d_depth, unsigned int *d_fixedX, unsigned int *d_fixedXV, unsigned int *d_fixedTabu, int *d_fixedbit, int *d_fixedvalue, int *d_tabu, short int *d_chaos, int *d_btth, int *d_bttrial0, int *d_bttrial1, float *d_btreward0, float *d_btreward1, int *d_bttrial0tmp, int *d_bttrial1tmp, float *d_btreward0tmp, float *d_btreward1tmp, short int *d_fixvalue) {

  int DeltaE[BIT_PER_THREAD], BestDeltaE[BIT_PER_THREAD];
  unsigned int X, BestX;
  int min;
  unsigned int h_id, h_id2, h_best;
  int total_trial = M + *d_depth;

  __shared__ long long int s_CurrentE, s_BeforeE;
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
    //DeltaE[i] = d_Q[threadIdx.x + N_THREADS * i];
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    s_CurrentE = d_BestE[blockIdx.x];
    //s_CurrentE = 0;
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

  /* determin h_id (fixed bit) randomly */
  int treeIdx = 0;
  h_id = *d_depth * N_BLOCKS + blockIdx.x;
  h_id = ((h_id >> 16) ^ h_id) * 0x45d9f3b;
  h_id = ((h_id >> 16) ^ h_id) * 0x45d9f3b;
  h_id = (h_id >> 16) ^ h_id;
  h_id = h_id % M;

  /* determin fixed value 0 or 1 with chaos */
  if (d_chaos[*d_depth * INTER_DECISION_SAMPLING_INTERVAL + blockIdx.x] < d_btth[h_id]) {
    if (threadIdx.x == 0) {
      atomicAdd(&d_bttrial0tmp[h_id], 1);
    }
    h_id2 = 0;
  } else {
    if (threadIdx.x == 0) {
      atomicAdd(&d_bttrial1tmp[h_id], 1);
    }
    h_id2 = 1;
  }
  __syncthreads();

  
  // for (int i = 0; i < LOG_BTREE_SIZE; i++) {
  //   //if (d_chaos[*d_depth * INTER_DECISION_SAMPLING_INTERVAL + i * INTER_BIT_SAMPLING_INTERVAL] < d_btth[blockIdx.x * BTREE_SIZE + treeIdx]) {
  //   //if (d_chaos[*d_depth * INTER_DECISION_SAMPLING_INTERVAL + i * INTER_BIT_SAMPLING_INTERVAL + blockIdx.x] < d_btth[blockIdx.x * BTREE_SIZE + treeIdx]) {
  //   if (d_chaos[*d_depth * INTER_DECISION_SAMPLING_INTERVAL + i * INTER_BIT_SAMPLING_INTERVAL + blockIdx.x] < d_btth[treeIdx]) {
  //     //0
  //     if (threadIdx.x == 0) {
  // 	//d_bttrial0[blockIdx.x * BTREE_SIZE + treeIdx] += 1;
  // 	atomicAdd(&d_bttrial0tmp[treeIdx], 1);
  // 	//atomicAdd(&d_bttrial1tmp[treeIdx], 1);
  //     }
  //     treeIdx += treeIdx + 1;      
  //   } else {
  //     //1
  //     if (threadIdx.x == 0) {
  // 	//d_bttrial1[blockIdx.x * BTREE_SIZE + treeIdx] += 1;
  // 	atomicAdd(&d_bttrial1tmp[treeIdx], 1);
  // 	//atomicAdd(&d_bttrial0tmp[treeIdx], 1);
  //     }
  //     h_id |= (1 << (LOG_BTREE_SIZE - i - 1));
  //     treeIdx += treeIdx + 2;
  //   }
  //   __syncthreads();
  // }
  // h_id2 = h_id;//slot machine
  // //h_id = (h_id + (blockIdx.x / 2) * (2 * M / N_BLOCKS)) % M;//bit
  // h_id = h_id % M; 
  
           
  if (threadIdx.x == 0) {
    flip = h_id;
    if (d_fixedTabu[h_id] > 0) {
      unfix = 1;
    } else {
      unfix = 0;
    }
    s_BeforeE = s_CurrentE;
  }
  __syncthreads();
      

  if (threadIdx.x == h_id % N_THREADS) {
    //flipvalue = (blockIdx.x + 1) % 2;
    flipvalue = h_id2;
    d_fixvalue[blockIdx.x] = flipvalue;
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

  /* update temporal btree except for threshold*/
  treeIdx = 0;
  float omega;
  if ((unfix == 0) && (threadIdx.x == 0)) {
    for (int i = 0; i < LOG_BTREE_SIZE; i++) {
      if (minE < s_BeforeE) {
	//if (((h_id2 >> (LOG_BTREE_SIZE - i - 1)) & 1) == 0) {
	if (h_id2 == 0) {
	  //d_btreward0[blockIdx.x * BTREE_SIZE + treeIdx] += 1.0;
	  atomicAdd(&d_btreward0tmp[treeIdx], 1.0);
	  // if (TH_DELTA + FORGET_RATE * d_btth[blockIdx.x * BTREE_SIZE + treeIdx] <= THRESHOLD_Z) {
	  //   d_btth[blockIdx.x * BTREE_SIZE + treeIdx] = TH_DELTA + FORGET_RATE * d_btth[blockIdx.x * BTREE_SIZE + treeIdx];
	  // }
	  treeIdx += treeIdx + 1;
	} else {
	  //d_btreward1[blockIdx.x * BTREE_SIZE + treeIdx] += 1.0;
	  atomicAdd(&d_btreward1tmp[treeIdx], 1.0);
	  // if (-TH_DELTA + FORGET_RATE * d_btth[blockIdx.x * BTREE_SIZE + treeIdx] >= -THRESHOLD_Z) {
	  //   d_btth[blockIdx.x * BTREE_SIZE + treeIdx] = -TH_DELTA + FORGET_RATE * d_btth[blockIdx.x * BTREE_SIZE + treeIdx];
	  // }
	  treeIdx += treeIdx + 2;
	}
      }
      // } else if (min == s_BeforeE) {
      // 	if (((h_id2 >> (LOG_BTREE_SIZE - i - 1)) & 1) == 0) {
      // 	  d_btreward0[blockIdx.x * BTREE_SIZE + treeIdx] += 0.5;	 
      // 	  treeIdx += treeIdx + 1;
      // 	} else {
      // 	  d_btreward1[blockIdx.x * BTREE_SIZE + treeIdx] += 0.5;
      // 	  treeIdx += treeIdx + 2;
      // 	}
      // } else {
      // 	//omega = ((d_btreward0[blockIdx.x * BTREE_SIZE + treeIdx] / d_bttrial0[blockIdx.x * BTREE_SIZE + treeIdx]) + (d_btreward1[blockIdx.x * BTREE_SIZE + treeIdx] / d_bttrial1[blockIdx.x * BTREE_SIZE + treeIdx])) / (2 - ((d_btreward0[blockIdx.x * BTREE_SIZE + treeIdx] / d_bttrial0[blockIdx.x * BTREE_SIZE + treeIdx]) + (d_btreward1[blockIdx.x * BTREE_SIZE + treeIdx] / d_bttrial1[blockIdx.x * BTREE_SIZE + treeIdx])));
      // 	//printf("omega %f p %f p %f\n", omega, bt.reward0 / bt.trial0, bt.reward1 / bt.trial1);
      // 	if (((h_id2 >> (LOG_BTREE_SIZE - i - 1)) & 1) == 0) {
      // 	  //d_btreward0[blockIdx.x * BTREE_SIZE + treeIdx] -= 1.0;
      // 	  if (omega + FORGET_RATE * d_btth[blockIdx.x * BTREE_SIZE + treeIdx] <= THRESHOLD_Z) {
      // 	    d_btth[blockIdx.x * BTREE_SIZE + treeIdx] = omega + FORGET_RATE * d_btth[blockIdx.x * BTREE_SIZE + treeIdx];
      // 	    if (blockIdx.x == 0) {
      // 	      //printf("block %d h_id2 %d h_id %d i %d, 1, %d\n", blockIdx.x, h_id2, h_id, i, bt.th);
      // 	    }
      // 	  }
      // 	  //printf("th %d\n", bt.th);
      // 	  treeIdx += treeIdx + 1;
      // 	} else {
      // 	  //d_btreward1[blockIdx.x * BTREE_SIZE + treeIdx] -= 1.0;
      // 	  if (-omega + FORGET_RATE * d_btth[blockIdx.x * BTREE_SIZE + treeIdx] >= -THRESHOLD_Z) {
      // 	    d_btth[blockIdx.x * BTREE_SIZE + treeIdx] = -omega + FORGET_RATE * d_btth[blockIdx.x * BTREE_SIZE + treeIdx];
      // 	    if (blockIdx.x == 0) {
      // 	      //printf("block %d h_id2 %d h_id %d i %d, 1, %d\n", blockIdx.x, h_id2, h_id, i, bt.th);
      // 	    }
      // 	  }
      // 	  //printf("th %d\n", bt.th);
      // 	  treeIdx += treeIdx + 2;
      // 	}
    }
  }
  __syncthreads();
      
  /* update ucb */
  // if (threadIdx.x == 0) {
  //   d_ucb[(h_id / UCB_PER_BLOCK) * (2 * UCB_PER_BLOCK) + (blockIdx.x % 2) * UCB_PER_BLOCK + h_id % UCB_PER_BLOCK].trial += 1;
  //   d_ucb[(h_id / UCB_PER_BLOCK) * (2 * UCB_PER_BLOCK) + ((blockIdx.x + 1) % 2) * UCB_PER_BLOCK + h_id % UCB_PER_BLOCK].trial += 1; //0<->1
  //   //printf("update %d %d\n", h_id, (h_id / UCB_PER_BLOCK) * (2 * UCB_PER_BLOCK) + (blockIdx.x % 2) * UCB_PER_BLOCK + h_id % UCB_PER_BLOCK);
  //   if (unfix == 0) {	  
  //     if (minE < s_BeforeE) {
  // 	//d_ucb[blockIdx.x * UCB_PER_BLOCK + h_id].total_reward += 1.0;
  // 	d_ucb[(h_id / UCB_PER_BLOCK) * (2 * UCB_PER_BLOCK) + (blockIdx.x % 2) * UCB_PER_BLOCK + h_id % UCB_PER_BLOCK].total_reward += 1.0;
  // 	//printf("UPDATE + 1.0\n");
  //     } else if (minE == s_BeforeE) {
  // 	d_ucb[(h_id / UCB_PER_BLOCK) * (2 * UCB_PER_BLOCK) + (blockIdx.x % 2) * UCB_PER_BLOCK + h_id % UCB_PER_BLOCK].total_reward += 0.5;
  // 	d_ucb[(h_id / UCB_PER_BLOCK) * (2 * UCB_PER_BLOCK) + ((blockIdx.x + 1) % 2) * UCB_PER_BLOCK + h_id % UCB_PER_BLOCK].total_reward += 0.5;//0<->1
  // 	//printf("UPDATE + 0.5\n");
  //     } else {
  // 	d_ucb[(h_id / UCB_PER_BLOCK) * (2 * UCB_PER_BLOCK) + ((blockIdx.x + 1) % 2) * UCB_PER_BLOCK + h_id % UCB_PER_BLOCK].total_reward += 1.0;//0<->1
  // 	//printf("UPDATE + 0.0\n");
  //     }
  //   }
  // }
  // __syncthreads();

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

  __syncthreads();
  
  return;
}

__global__
void update_btree (int *d_btth, int *d_bttrial0, int *d_bttrial1, float *d_btreward0, float *d_btreward1, int *d_bttrial0tmp, int *d_bttrial1tmp, float *d_btreward0tmp, float *d_btreward1tmp) {
  if (blockIdx.x != 0) return;

  int trial0, trial1;
  float reward0, reward1;
  double omega;

  for (int i = 0; i < BIT_PER_THREAD * 2; i++) {
    //threadIdx.x + N_THREADS * i
    __syncthreads();
    if (threadIdx.x + N_THREADS * i > BTREE_SIZE) break;
    trial0 = d_bttrial0tmp[threadIdx.x + N_THREADS * i];
    trial1 = d_bttrial1tmp[threadIdx.x + N_THREADS * i];
    reward0 = d_btreward0tmp[threadIdx.x + N_THREADS * i];
    reward1 = d_btreward1tmp[threadIdx.x + N_THREADS * i];
    // OK: reward0/1 NG: trial0/1 - reward0/1

    // if (trial0 + trial1 > 0)
    //   printf("%d %d %f %f\n", trial0, trial1, reward0, reward1);

    for (int j = 0; j < reward0; j++) {
      if (d_btth[threadIdx.x + N_THREADS * i] < THRESHOLD_Z) {
	d_btth[threadIdx.x + N_THREADS * i] = TH_DELTA + FORGET_RATE * d_btth[threadIdx.x + N_THREADS * i]; //should use atomic?
      }
    }
    for (int j = 0; j < reward1; j++) {
      if (d_btth[threadIdx.x + N_THREADS * i] > -THRESHOLD_Z) {
	d_btth[threadIdx.x + N_THREADS * i] = -TH_DELTA + FORGET_RATE * d_btth[threadIdx.x + N_THREADS * i]; //should use atomic?
      }
    }

    d_bttrial0[threadIdx.x + N_THREADS * i] += trial0;
    d_bttrial1[threadIdx.x + N_THREADS * i] += trial1;
    d_btreward0[threadIdx.x + N_THREADS * i] += reward0;
    d_btreward1[threadIdx.x + N_THREADS * i] += reward1;
    omega = (d_btreward0[threadIdx.x + N_THREADS * i] / d_bttrial0[threadIdx.x + N_THREADS * i] + d_btreward1[threadIdx.x + N_THREADS * i] / d_bttrial1[threadIdx.x + N_THREADS * i]) / (2.0 - (d_btreward0[threadIdx.x + N_THREADS * i] / d_bttrial0[threadIdx.x + N_THREADS * i] + d_btreward1[threadIdx.x + N_THREADS * i] / d_bttrial1[threadIdx.x + N_THREADS * i]));
    for (int j = 0; j < trial0 - reward0; j++) {
      if (d_btth[threadIdx.x + N_THREADS * i] < THRESHOLD_Z) {
	d_btth[threadIdx.x + N_THREADS * i] = omega + FORGET_RATE * d_btth[threadIdx.x + N_THREADS * i];
      }
    }
    for (int j = 0; j < trial1 - reward1; j++) {
      if (d_btth[threadIdx.x + N_THREADS * i] > -THRESHOLD_Z) {
	d_btth[threadIdx.x + N_THREADS * i] = -omega + FORGET_RATE * d_btth[threadIdx.x + N_THREADS * i];
      }
    }
    d_bttrial0tmp[threadIdx.x + N_THREADS * i] = 0;
    d_bttrial1tmp[threadIdx.x + N_THREADS * i] = 0;
    d_btreward0tmp[threadIdx.x + N_THREADS * i] = 0;
    d_btreward1tmp[threadIdx.x + N_THREADS * i] = 0;
  }
  return;
}

__global__
void min_block (long long int *d_minE, long long int *d_BestE, int *d_bestblock, int *d_fixedbit, int *d_fixedvalue, unsigned int *d_fixedX, unsigned int *d_fixedXV, unsigned int *d_fixedTabu, short int *d_fixvalue) {
  if (threadIdx.x == 0) {
    atomicMin(d_minE, d_BestE[blockIdx.x]);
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
      //printf("fix %d\n", d_fixedbit[blockIdx.x]);
      d_fixedX[d_fixedbit[blockIdx.x] % N_THREADS] |= ((unsigned int)1 << (d_fixedbit[blockIdx.x] / N_THREADS));
      if (d_fixedTabu[d_fixedbit[blockIdx.x]] > 0) {
	d_fixedTabu[d_fixedbit[blockIdx.x]] = 1;
      } else {
	d_fixedTabu[d_fixedbit[blockIdx.x]] = FIX_TABU + 1;
      }
      //if (blockIdx.x % 2 == 1) {//TODO
      if (d_fixvalue[blockIdx.x] == 1) {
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
void update_fixedTabu (unsigned int *d_fixedTabu) {
  if (blockIdx.x == 0) {
    for (int k = 0; k < BIT_PER_THREAD; k++) {
      if (d_fixedTabu[threadIdx.x + N_THREADS * k] > 0) {
	d_fixedTabu[threadIdx.x + N_THREADS * k]--;
	//atomicAdd(&d_fixedTabu[threadIdx.x + N_THREADS * k], -1);
      }
      __syncthreads();
    }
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
    d_BestX[blockIdx.x * N_THREADS + N_THREADS + threadIdx.x] = d_BestX[blockIdx.x * N_THREADS + threadIdx.x];
    for (int i = 0; i < BIT_PER_THREAD; i++) {
      d_DeltaE[blockIdx.x * N + N + threadIdx.x + N_THREADS * i] = d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i];
    }
    if (threadIdx.x == 0) {
      d_BestE[blockIdx.x  + 1] = d_BestE[blockIdx.x];
    }
  } else {
    d_BestX[blockIdx.x * N_THREADS + threadIdx.x] = d_BestX[blockIdx.x * N_THREADS + N_THREADS + threadIdx.x];
    for (int i = 0; i < BIT_PER_THREAD; i++) {
      d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i] = d_DeltaE[blockIdx.x * N + N + threadIdx.x + N_THREADS * i];
    }
    if (threadIdx.x == 0) {
      d_BestE[blockIdx.x] = d_BestE[blockIdx.x + 1];
    }
  }
}
