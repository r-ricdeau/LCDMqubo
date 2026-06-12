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

  if (blockIdx.x != 0) return;
  for (int i = 0; i < BIT_PER_THREAD * 2; i++) {
    if (threadIdx.x + N_THREADS * i < BTREE_SIZE) {
      d_btth[threadIdx.x + N_THREADS * i] = 0;
      d_bttrial0[threadIdx.x + N_THREADS * i] = 1;
      d_bttrial1[threadIdx.x + N_THREADS * i] = 1;
      d_btreward0[threadIdx.x + N_THREADS * i] = 0.5;
      d_btreward1[threadIdx.x + N_THREADS * i] = 0.5;
    }
    __syncthreads();
  }
  return;
}

__global__
void init_fixedTabu (unsigned int *d_fixedTabu, unsigned int *d_fixedX, unsigned int *d_fixedXV) {
  if (blockIdx.x == 0) {
    d_fixedX[threadIdx.x] = 0;
    d_fixedXV[threadIdx.x] = 0;
    for (int k = 0; k < BIT_PER_THREAD; k++) {
      d_fixedTabu[threadIdx.x + N_THREADS * k] = 0;      
      __syncthreads();
    }
  }
}

__global__
void init_btree2 (int *d_btth, int *d_bttrial0, int *d_bttrial1, float *d_btreward0, float *d_btreward1) {

  for (int i = 0; i < BIT_PER_THREAD; i++) {
    if (threadIdx.x + N_THREADS * i < BTREE_SIZE) {
      //d_btth[blockIdx.x * BTREE_SIZE + threadIdx.x + N_THREADS * i] = 0;
      d_bttrial0[blockIdx.x * BTREE_SIZE + threadIdx.x + N_THREADS * i] = 1;
      d_bttrial1[blockIdx.x * BTREE_SIZE + threadIdx.x + N_THREADS * i] = 1;
      d_btreward0[blockIdx.x * BTREE_SIZE + threadIdx.x + N_THREADS * i] = 0.5;
      d_btreward1[blockIdx.x * BTREE_SIZE + threadIdx.x + N_THREADS * i] = 0.5;
    }
  }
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

__global__//JUST TRY
void chaosflip (const short int* __restrict__ d_W, int* d_DeltaE, long long int *d_BestE, unsigned int *d_BestX, unsigned int *d_flips, const int* __restrict__ d_gpuid, int *d_depth, unsigned int *d_fixedX, unsigned int *d_fixedXV, unsigned int *d_fixedTabu, int *d_fixedbit, int *d_fixedvalue, int *d_tabu, short int *d_chaos, int *d_btth, int *d_bttrial0, int *d_bttrial1, float *d_btreward0, float *d_btreward1) {
  
  int DeltaE[BIT_PER_THREAD];
  float reward0[BIT_PER_THREAD], reward1[BIT_PER_THREAD], th[BIT_PER_THREAD];
  int trial0[BIT_PER_THREAD], trial1[BIT_PER_THREAD];
  unsigned int X;
  unsigned int h_id, h_id2;

  int flip;
  __shared__ int s_flip;
  __shared__ unsigned int flipvalue, flips;
  __shared__ long long int s_CurrentE;

  X = d_BestX[blockIdx.x * N_THREADS + threadIdx.x];
  for (int i = 0; i < BIT_PER_THREAD; i++) {
    DeltaE[i] = (int)d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i];
    th[i] = 0;
    reward0[i] = 0.5;
    reward1[i] = 0.5;
    trial0[i] = 1;
    trial1[i] = 1;
  }
  if (threadIdx.x == 0) {
    s_CurrentE = 0;
  }
  __syncthreads();
  __threadfence_block();

  /* implementation A */
  // for (int i = 0; i < BIT_PER_THREAD; i++) {
  //   if (threadIdx.x + N_THREADS * i < M) break;
  //   if (d_chaos[*d_depth * INTER_DECISION_SAMPLING_INTERVAL + i * INTER_BIT_SAMPLING_INTERVAL] < d_btree[blockIdx.x * M + threadIdx.x + N_THREADS * i].th) {
  //     //0
  //     if (threadIdx.x == 0) {
  // 	d_btree[blockIdx.x * M + threadIdx.x + N_THREADS * i].trial0 += 1;
  //     }
  //   } else {
  //     //1
  //     if (threadIdx.x == 0) {
  // 	d_btree[blockIdx.x * BTREE_SIZE + treeIdx].trial1 += 1;
  //     }
  //   }
  // }  
  // __syncthreads();

  /* implementation B */
  for (int cycle = 0; cycle < SEARCH_STEP; cycle++) {
    for (int i = 0; i < M; i++) {
      //if (d_chaos[*d_depth * INTER_DECISION_SAMPLING_INTERVAL + i * INTER_BIT_SAMPLING_INTERVAL + blockIdx.x] < d_btree[blockIdx.x * M + i].th) {

      for (int j = 0; j < BIT_PER_THREAD; j++) {
	if (i == threadIdx.x + N_THREADS * j) {	  
	  flipvalue = (X >> j) & 1;
	  if (d_chaos[cycle * INTER_DECISION_SAMPLING_INTERVAL + i * INTER_BIT_SAMPLING_INTERVAL + blockIdx.x] < th[i]) {
	    //if (d_chaos[cycle * INTER_DECISION_SAMPLING_INTERVAL + i * INTER_BIT_SAMPLING_INTERVAL] < d_btth[blockIdx.x * BTREE_SIZE + i]) {
	    if (flipvalue == 1) {
	      //flip
	      s_flip = 1;
	      trial0[j]++;	      
	    } else {
	      //not flip
	      s_flip = 0;
	    }
	  } else {
	    if (flipvalue == 0) {
	      //flip
	      s_flip = 1;
	      trial1[j]++;
	    } else {
	      //notflip
	      s_flip = 0;
	    }
	  }
	}	
      }
      __syncthreads();
      __threadfence_block();

      if (s_flip == 0) continue;

      flip = i;
      for (int k = 0; k < BIT_PER_THREAD; k++) {
	DeltaE[k] += (int)((1 - 2 * (int)(flipvalue ^ (((X >> k) & 1)))) * (int)d_W[flip * N + (threadIdx.x + N_THREADS * k)]);
	if (threadIdx.x + N_THREADS * k == flip) {
	  s_CurrentE += DeltaE[k];	  
	  if (DeltaE[k] < 0) {
	    if (flipvalue == 1) {
	      reward0[k] += 1.0;
	      th[k] = TH_DELTA + FORGET_RATE + th[k];	      
	    } else {
	      reward1[k] += 1.0;
	      th[k] = -TH_DELTA + FORGET_RATE + th[k];
	    }
	  } else {
	    if (flipvalue == 1) {
	      th[k] = -((reward0[k] / trial0[k] + reward1[k] / trial1[k]) / (2 - (reward0[k] / trial0[k] + reward1[k] / trial1[k]))) + FORGET_RATE * th[k];
	    } else {
	      th[k] = ((reward0[k] / trial0[k] + reward1[k] / trial1[k]) / (2 - (reward0[k] / trial0[k] + reward1[k] / trial1[k]))) + FORGET_RATE * th[k];	      
	    }
	  }
	  DeltaE[k] = -DeltaE[k];
	  X ^= ((unsigned int)1) << k;
	  flips++;	    
	} else {
	  if (cycle > 1) {
	    if (DeltaE[k] < 0) {
	      if (((X >> k) & 1) == 1) {
		trial0[k]++;
		reward0[k] += 1.0;
		th[k] = TH_DELTA + FORGET_RATE * th[k];
	      } else {
		trial1[k]++;
		reward1[k] += 1.0;
		th[k] = -TH_DELTA + FORGET_RATE * th[k];
	      }
	    } else {
	      float omega = (reward0[k] + reward1[k]) / (2.0 - (reward0[k] + reward1[k]));
	      if (((X >> k) & 1) == 1) {
		trial0[k]++;
		th[k] = omega + FORGET_RATE * th[k];
	      } else {
		trial1[k]++;
		th[k] = -omega + FORGET_RATE * th[k];
	      }
	    }
	  }
	}
	__syncthreads();
	__threadfence_block();
      }
      __syncthreads();
      __threadfence_block();
    }
    __syncthreads();
    __threadfence_block();
  }

  
  __syncthreads();
  __threadfence_block();

  /* store */
  d_BestX[blockIdx.x * N_THREADS + threadIdx.x] = X;
  for (int i = 0; i < BIT_PER_THREAD; i++) {
    d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i] = DeltaE[i];
  }
  __syncthreads();
  __threadfence_block();
  if (threadIdx.x == 0) {
    //printf("%ld\n", s_CurrentE);
    d_BestE[blockIdx.x] = s_CurrentE;
  }
  __syncthreads();
  __threadfence_block();
  return;
}

__global__
void qubosolver2 (const int* __restrict__ d_Q, const short int* __restrict__ d_W, int* d_DeltaE, long long int *d_BestE, long long int *d_BestE_before, unsigned int *d_BestX, unsigned int *d_flips, const int* __restrict__ d_gpuid, int *d_depth, unsigned int *d_fixedX, unsigned int *d_fixedXV, unsigned int *d_fixedTabu, int *d_fixedbit, int *d_fixedvalue, int *d_tabu, short int *d_chaos, int *d_btth, int *d_bttrial0, int *d_bttrial1, float *d_btreward0, float *d_btreward1, int *d_bttrial0tmp, int *d_bttrial1tmp, float *d_btreward0tmp, float *d_btreward1tmp, int *d_fixvalue, int *d_hid) {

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

  /* determin h_id (fixed bit) with btree */
  int treeIdx = 0;
  h_id = 0;
  for (int i = 0; i < LOG_BTREE_SIZE; i++) {
    //if (d_chaos[*d_depth * INTER_DECISION_SAMPLING_INTERVAL + i * INTER_BIT_SAMPLING_INTERVAL] < d_btth[treeIdx]) {
    //if (d_chaos[*d_depth * INTER_DECISION_SAMPLING_INTERVAL + i * INTER_BIT_SAMPLING_INTERVAL + blockIdx.x] < d_btth[treeIdx]) {
    if (d_chaos[*d_depth * INTER_DECISION_SAMPLING_INTERVAL + i * INTER_BIT_SAMPLING_INTERVAL + blockIdx.x / 2] < d_btth[treeIdx]) {
      //0
      // if (threadIdx.x + blockIdx.x == 0) 
      // 	printf("%d select 0 because d_chaos[%d] %d < th[%d] %d\n", i, *d_depth * INTER_DECISION_SAMPLING_INTERVAL + i * INTER_BIT_SAMPLING_INTERVAL + blockIdx.x / 2, d_chaos[*d_depth * INTER_DECISION_SAMPLING_INTERVAL + i * INTER_BIT_SAMPLING_INTERVAL + blockIdx.x / 2], treeIdx, d_btth[treeIdx]);
      if ((threadIdx.x == 0) && (blockIdx.x % 2 == 0)) {
	//d_bttrial0[blockIdx.x * BTREE_SIZE + treeIdx] += 1;
	atomicAdd(&d_bttrial0tmp[treeIdx], 1);
	//atomicAdd(&d_bttrial1tmp[treeIdx], 1);
      }
      treeIdx += treeIdx + 1;
    } else {
      //1
      // if (threadIdx.x + blockIdx.x == 0) 
      // 	printf("%d select 1 because d_chaos[%d] %d < th[%d] %d\n", i, *d_depth * INTER_DECISION_SAMPLING_INTERVAL + i * INTER_BIT_SAMPLING_INTERVAL + blockIdx.x / 2, d_chaos[*d_depth * INTER_DECISION_SAMPLING_INTERVAL + i * INTER_BIT_SAMPLING_INTERVAL + blockIdx.x / 2], treeIdx, d_btth[treeIdx]);
      if ((threadIdx.x == 0) && (blockIdx.x % 2 == 0)) {
	//d_bttrial1[blockIdx.x * BTREE_SIZE + treeIdx] += 1;
	atomicAdd(&d_bttrial1tmp[treeIdx], 1);
	//atomicAdd(&d_bttrial0tmp[treeIdx], 1);
      }
      h_id |= (1 << (LOG_BTREE_SIZE - i - 1));
      treeIdx += treeIdx + 2;
    }
    __syncthreads();
  }
  h_id2 = h_id;//slot machine
  //h_id = (h_id + (blockIdx.x / 2) * (2 * M / N_BLOCKS)) % M;//bit
  h_id = h_id % (BTREE_SIZE / 2);
  
  // if (threadIdx.x == 0) {
  //   printf("block %d: play %d (%d)\n", blockIdx.x, h_id2, h_id);
  // }
           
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
    flipvalue = (blockIdx.x + 1) % 2;
    // if (h_id2 > BTREE_SIZE / 2) flipvalue = 1;
    // else flipvalue = 0;
    //flipvalue = blockIdx.x % 2;
    atomicExch(&d_fixvalue[blockIdx.x], flipvalue);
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


  /* go to a local optimal soluciont */
  X = BestX;
  for (int k = 0; k < BIT_PER_THREAD; k++) {
    DeltaE[k] = BestDeltaE[k];
  }
  if (threadIdx.x == 0) {
    s_CurrentE = minE;    
  }
  __syncthreads();
  
  for (;;) {
    __syncthreads();
    f.flipthread = 0;
    f.flipbit = 0;
    min = INT_MAX >> 10;

    for (int k = 0; k < BIT_PER_THREAD; k++) {
      if ((min > DeltaE[k]) && ((threadIdx.x + N_THREADS * k != h_id) || (unfix == 1)) && (threadIdx.x + N_THREADS * k < M)) {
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
  	  atomicExch(&d_tabu[blockIdx.x * N + threadIdx.x + N_THREADS * k], TABU_SIZE);
  	  flips++;	    
  	} else {
  	  atomicSub(&d_tabu[blockIdx.x * N + threadIdx.x + N_THREADS * k], 1);
  	}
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

    if ((DeltaEtmp[0] >> 10) >= 0) break;
  }
       
  if (threadIdx.x == 0) {
    d_BestE[blockIdx.x] = minE;
  }
  __syncthreads();
  __threadfence();


  d_BestX[blockIdx.x * N_THREADS + threadIdx.x] = BestX;
  for (int i = 0; i < BIT_PER_THREAD; i++) {
    d_DeltaE[blockIdx.x * N + threadIdx.x + N_THREADS * i] = BestDeltaE[i];
  }
  if (threadIdx.x == 0) {
    d_BestE[blockIdx.x] = minE;
    d_hid[blockIdx.x] = h_id2;
    d_fixedbit[blockIdx.x] = h_best;
    //printf("%lld(%d) ", minE, blockIdx.x);
  }
}

__global__
void qubosolver2_2 (const int* __restrict__ d_Q, const short int* __restrict__ d_W, int* d_DeltaE, long long int *d_BestE, long long int *d_BestE_before, unsigned int *d_BestX, unsigned int *d_flips, const int* __restrict__ d_gpuid, int *d_depth, unsigned int *d_fixedX, unsigned int *d_fixedXV, unsigned int *d_fixedTabu, int *d_fixedbit, int *d_fixedvalue, int *d_tabu, short int *d_chaos, int *d_btth, int *d_bttrial0, int *d_bttrial1, float *d_btreward0, float *d_btreward1, int *d_bttrial0tmp, int *d_bttrial1tmp, float *d_btreward0tmp, float *d_btreward1tmp, int *d_fixvalue, int *d_hid) {

  int treeIdx;
  unsigned int h_id2;

  /* update temporal btree except for threshold*/
  treeIdx = 0;
  if ((d_fixedTabu[d_hid[blockIdx.x]] <= 0) && (threadIdx.x == 0)) {
    h_id2 = d_hid[blockIdx.x];
    for (int i = 0; i < LOG_BTREE_SIZE; i++) {
      //if (minE < s_BeforeE) {
      if (blockIdx.x % 2 == 0) {
	if ((d_BestE[blockIdx.x] < d_BestE[blockIdx.x + 1]) && (h_id2 < BTREE_SIZE / 2)) {
	  //if ((d_BestE[blockIdx.x] < d_BestE[blockIdx.x + 1]) && (h_id2 < BTREE_SIZE / 2) && (d_BestE[blockIdx.x] < d_BestE_before[blockIdx.x])) {
	  //if (d_BestE[blockIdx.x] <= d_BestE[blockIdx.x + 1]) {
	  // if (blockIdx.x == 0) 
	  //   printf("reward to %d because %ld < %ld\n", h_id2, d_BestE[blockIdx.x], d_BestE[blockIdx.x + 1]);
	  if (((h_id2 >> (LOG_BTREE_SIZE - i - 1)) & 1) == 0) {	  
	    //d_btreward0[blockIdx.x * BTREE_SIZE + treeIdx] += 1.0;
	    atomicAdd(&d_btreward0tmp[treeIdx], 1.0);
	    //printf("add 1.0 to reward0[%d]\n", treeIdx);
	    // if (TH_DELTA + FORGET_RATE * d_btth[blockIdx.x * BTREE_SIZE + treeIdx] <= THRESHOLD_Z) {
	    //   d_btth[blockIdx.x * BTREE_SIZE + treeIdx] = TH_DELTA + FORGET_RATE * d_btth[blockIdx.x * BTREE_SIZE + treeIdx];
	    // }
	    treeIdx += treeIdx + 1;
	  } else {
	    //d_btreward1[blockIdx.x * BTREE_SIZE + treeIdx] += 1.0;
	    atomicAdd(&d_btreward1tmp[treeIdx], 1.0);
	    //printf("add 1.0 to reward1[%d]\n", treeIdx);
	    // if (-TH_DELTA + FORGET_RATE * d_btth[blockIdx.x * BTREE_SIZE + treeIdx] >= -THRESHOLD_Z) {
	    //   d_btth[blockIdx.x * BTREE_SIZE + treeIdx] = -TH_DELTA + FORGET_RATE * d_btth[blockIdx.x * BTREE_SIZE + treeIdx];
	    // }
	    treeIdx += treeIdx + 2;
	  }
	} else if ((d_BestE[blockIdx.x] > d_BestE[blockIdx.x + 1]) && (h_id2 >= BTREE_SIZE / 2)) {
	  //} else if ((d_BestE[blockIdx.x] > d_BestE[blockIdx.x + 1]) && (h_id2 >= BTREE_SIZE / 2) && (d_BestE[blockIdx.x + 1] < d_BestE_before[blockIdx.x + 1])) {
	  //} else if (d_BestE[blockIdx.x] > d_BestE[blockIdx.x + 1]) {
	  // if (blockIdx.x == 0) 
	  //   printf("reward to %d because %ld > %ld\n", h_id2, d_BestE[blockIdx.x], d_BestE[blockIdx.x + 1]);
	  if (((h_id2 >> (LOG_BTREE_SIZE - i - 1)) & 1) == 0) {	  
	    //d_btreward0[blockIdx.x * BTREE_SIZE + treeIdx] += 1.0;
	    atomicAdd(&d_btreward0tmp[treeIdx], 1.0);
	    //printf("add 1.0 to reward0[%d]\n", treeIdx);
	    // if (TH_DELTA + FORGET_RATE * d_btth[blockIdx.x * BTREE_SIZE + treeIdx] <= THRESHOLD_Z) {
	    //   d_btth[blockIdx.x * BTREE_SIZE + treeIdx] = TH_DELTA + FORGET_RATE * d_btth[blockIdx.x * BTREE_SIZE + treeIdx];
	    // }
	    treeIdx += treeIdx + 1;
	  } else {
	    //d_btreward1[blockIdx.x * BTREE_SIZE + treeIdx] += 1.0;
	    atomicAdd(&d_btreward1tmp[treeIdx], 1.0);
	    //printf("add 1.0 to reward1[%d]\n", treeIdx);
	    // if (-TH_DELTA + FORGET_RATE * d_btth[blockIdx.x * BTREE_SIZE + treeIdx] >= -THRESHOLD_Z) {
	    //   d_btth[blockIdx.x * BTREE_SIZE + treeIdx] = -TH_DELTA + FORGET_RATE * d_btth[blockIdx.x * BTREE_SIZE + treeIdx];
	    // }
	    treeIdx += treeIdx + 2;
	  }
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
  
  return;
}

__global__
void qubosolver2_3 (long long int *d_BestE, long long int *d_BestE_before) {
  if (threadIdx.x == 0) {
    d_BestE_before[blockIdx.x] = d_BestE[blockIdx.x];
  }
}

__global__
void update_btree (int *d_btth, int *d_bttrial0, int *d_bttrial1, float *d_btreward0, float *d_btreward1, int *d_bttrial0tmp, int *d_bttrial1tmp, float *d_btreward0tmp, float *d_btreward1tmp) {
  if (blockIdx.x != 0) return;

  int trial0, trial1, th;
  float reward0, reward1;
  double omega;
  double newth;

  for (int i = 0; i < BIT_PER_THREAD * 2; i++) {
    if (threadIdx.x + N_THREADS * i < BTREE_SIZE) {
    //if (threadIdx.x + N_THREADS * i <= LOG_BTREE_SIZE) {
    //if (threadIdx.x + N_THREADS * i < LOG_BTREE_SIZE) {
      trial0 = d_bttrial0tmp[threadIdx.x + N_THREADS * i];
      trial1 = d_bttrial1tmp[threadIdx.x + N_THREADS * i];
      reward0 = d_btreward0tmp[threadIdx.x + N_THREADS * i];
      reward1 = d_btreward1tmp[threadIdx.x + N_THREADS * i];
      th = d_btth[threadIdx.x + N_THREADS * i];
      newth = (double)th;
      // OK: reward0/1 NG: trial0/1 - reward0/1
      
      omega = (d_btreward0[threadIdx.x + N_THREADS * i] / d_bttrial0[threadIdx.x + N_THREADS * i] + d_btreward1[threadIdx.x + N_THREADS * i] / d_bttrial1[threadIdx.x + N_THREADS * i]) / (2.0 - (d_btreward0[threadIdx.x + N_THREADS * i] / d_bttrial0[threadIdx.x + N_THREADS * i] + d_btreward1[threadIdx.x + N_THREADS * i] / d_bttrial1[threadIdx.x + N_THREADS * i]));
      
      atomicAdd(&d_bttrial0[threadIdx.x + N_THREADS * i], trial0);
      atomicAdd(&d_bttrial1[threadIdx.x + N_THREADS * i], trial1);
      atomicAdd(&d_btreward0[threadIdx.x + N_THREADS * i], reward0);
      atomicAdd(&d_btreward1[threadIdx.x + N_THREADS * i], reward1);

      trial0 = trial0 - reward0;//fail
      trial1 = trial1 - reward1;//fail

      for (;;) {
	if (reward0 > 0) {
	  newth *= FORGET_RATE;
	}
	if (reward1 > 0) {
	  newth *= FORGET_RATE;
	}
	if (trial0 > 0) {
	  newth *= FORGET_RATE;
	}
	if (trial1 > 0) {
	  newth *= FORGET_RATE;
	}
	
	if (reward0 > 0) {
	  newth += 1.0;
	  reward0--;
	}	
	if (reward1 > 0) {
	  newth -= 1.0;
	  reward1--;
	}
	if (trial0 > 0) {
	  newth += omega;
	  trial0--;
	}
	if (trial1 > 0) {
	  newth -= omega;
	  trial1--;
	}
	if (reward0 + reward1 + trial0 + trial1 == 0) break;
      }
      
      // for (int j = 0; j < reward1; j++) {
      // 	if (newth > -THRESHOLD_Z) {
      // 	  newth = -TH_DELTA + FORGET_RATE * newth;
      // 	}
      // }
      // for (int j = 0; j < trial1 - reward1; j++) {
      // 	if (newth > -THRESHOLD_Z) {
      // 	  newth = -omega + FORGET_RATE * newth;
      // 	}
      // }
      // for (int j = 0; j < reward0; j++) {
      // 	if (newth < THRESHOLD_Z) {
      // 	  newth = TH_DELTA + FORGET_RATE * newth;
      // 	}
      // }
      // for (int j = 0; j < trial0 - reward0; j++) {
      // 	if (newth < THRESHOLD_Z) {
      // 	  newth = omega + FORGET_RATE * newth;
      // 	}
      // }
      if (newth > THRESHOLD_Z) {
	//printf("aaaa\n");
	//newth = THRESHOLD_Z;
	newth = 0;
	// newth = -THRESHOLD_Z;
	// atomicExch(&d_bttrial0[threadIdx.x + N_THREADS * i], 1);
	// atomicExch(&d_bttrial1[threadIdx.x + N_THREADS * i], 1);
	// atomicExch(&d_btreward0[threadIdx.x + N_THREADS * i], 0.5);
	// atomicExch(&d_btreward1[threadIdx.x + N_THREADS * i], 0.5);
      } else if (newth < -THRESHOLD_Z) {
	//printf("bbbb\n");
	//newth = -THRESHOLD_Z;
	newth = 0;
	// newth = THRESHOLD_Z;
	// atomicExch(&d_bttrial0[threadIdx.x + N_THREADS * i], 1);
	// atomicExch(&d_bttrial1[threadIdx.x + N_THREADS * i], 1);
	// atomicExch(&d_btreward0[threadIdx.x + N_THREADS * i], 0.5);
	// atomicExch(&d_btreward1[threadIdx.x + N_THREADS * i], 0.5);
      }

      //newth = TH_DELTA * reward0 - TH_DELTA * reward1 + omega * (trial0 - reward0) - omega * (trial1 - reward1) + FORGET_RATE * th;
      d_btth[threadIdx.x + N_THREADS * i] = (int)newth;

      atomicExch(&d_bttrial0tmp[threadIdx.x + N_THREADS * i], 0);
      atomicExch(&d_bttrial1tmp[threadIdx.x + N_THREADS * i], 0);
      atomicExch(&d_btreward0tmp[threadIdx.x + N_THREADS * i], 0);
      atomicExch(&d_btreward1tmp[threadIdx.x + N_THREADS * i], 0);
    }
  }

  return;
}

__global__
void min_block (long long int *d_minE, long long int *d_BestE, int *d_bestblock, int *d_fixedbit, int *d_fixedvalue, unsigned int *d_fixedX, unsigned int *d_fixedXV, unsigned int *d_fixedTabu, int *d_fixvalue) {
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
      if (d_fixvalue[bestblock] == 1) {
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
void max_diff_block (long long int *d_minE, long long int *d_BestE, int *d_bestblock, int *d_fixedbit, int *d_fixedvalue, unsigned int *d_fixedX, unsigned int *d_fixedXV, unsigned int *d_fixedTabu, int *d_fixvalue, int *d_depth) {
  __shared__ int en[N_THREADS];//difference
  __shared__ int bid[N_THREADS];
  int bestblock;

  if (blockIdx.x == 0) {
    if (threadIdx.x < N_BLOCKS) {
      if (threadIdx.x % 2 == 0) {
	en[threadIdx.x] = d_BestE[threadIdx.x] - d_BestE[threadIdx.x + 1];	
      } else {
	en[threadIdx.x] = d_BestE[threadIdx.x] - d_BestE[threadIdx.x - 1];
      }
      //printf("en=%d  ", en[threadIdx.x]);
    } else {
      en[threadIdx.x] = 1;      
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
      printf("block %d is accepted. fix %d\n", bestblock, d_fixedbit[bestblock]);

      d_fixedX[d_fixedbit[bestblock] % N_THREADS] |= ((unsigned int)1 << (d_fixedbit[bestblock] / N_THREADS));
      if (d_fixedTabu[d_fixedbit[bestblock]] > 0) {
      	d_fixedTabu[d_fixedbit[bestblock]] = 1;
	//printf("fixedtabu[%d] = 1\n", d_fixedbit[bestblock]);
      } else {
      	d_fixedTabu[d_fixedbit[bestblock]] = FIX_TABU + 1;
	//d_fixedTabu[d_fixedbit[bestblock]] = FIX_TABU - *d_depth % FIX_TABU + 1;
	//printf("fixedtabu[%d] = FIX_TABU + 1\n", d_fixedbit[bestblock]);
      }
      if (d_fixvalue[bestblock] == 1) {
      // if (bestblock % 2 == 0) {
	d_fixedXV[d_fixedbit[bestblock] % N_THREADS] |= ((unsigned int)1 << (d_fixedbit[bestblock] / N_THREADS));
      } else {
	d_fixedXV[d_fixedbit[bestblock] % N_THREADS] = ~d_fixedXV[d_fixedbit[bestblock] % N_THREADS];
	d_fixedXV[d_fixedbit[bestblock] % N_THREADS] |= ((unsigned int)1 << (d_fixedbit[bestblock] / N_THREADS));
	d_fixedXV[d_fixedbit[bestblock] % N_THREADS] = ~d_fixedXV[d_fixedbit[bestblock] % N_THREADS];
      }

      d_fixedbit[0] = d_fixedbit[bestblock];//
      d_fixedbit[1] = bestblock;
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
      __syncthreads();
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
