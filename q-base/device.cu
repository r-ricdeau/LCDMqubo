__global__
void init_qv (spin *d_s, qv *d_qv) {
  int id;

  id = blockIdx.x * N_PER_BLOCK + threadIdx.x;
  if (id < N) {
    d_qv[id].qv0_0 = 0.0;
    //d_qv[id].qv0_0 = d_s[id].delta;
    
    d_qv[id].qv0_1 = -d_s[id].delta;
    //d_qv[id].qv0_1 = 0.0;
    
    d_qv[id].qv1_0 = d_s[id].delta;
    //d_qv[id].qv1_0 = 0.0;
    
    d_qv[id].qv1_1 = 0.0;
    //d_qv[id].qv1_1 = -d_s[id].delta;
  }  
}

__global__
void update_qv (spin *d_s, qv *d_qv, spin *d_flipsp) {
  int id;
  float maxnqv, maxnqv2;

  id = blockIdx.x * N_PER_BLOCK + threadIdx.x;

  if (id < N) {
    if (((d_s[id].x == 0) && (d_flipsp[0].delta == id)) || ((d_s[id].x == 1) && (d_flipsp[0].delta != id))) {
      if (d_qv[id].qv0_0 < d_qv[id].qv0_1) {
  	maxnqv = d_qv[id].qv0_1;
      } else {
  	maxnqv = d_qv[id].qv0_0;
      }
      if (d_qv[id].qv1_0 < d_qv[id].qv1_1) {
	maxnqv2 = d_qv[id].qv1_1;
      } else {
	maxnqv2 = d_qv[id].qv1_0;
      }
    } else {
      if (d_qv[id].qv1_0 < d_qv[id].qv1_1) {
	maxnqv = d_qv[id].qv1_1;
      } else {
	maxnqv = d_qv[id].qv1_0;
      }
      if (d_qv[id].qv0_0 < d_qv[id].qv0_1) {
  	maxnqv2 = d_qv[id].qv0_1;
      } else {
  	maxnqv2 = d_qv[id].qv0_0;
      }
    }

    if ((d_s[id].x == 0) && (d_flipsp[0].delta != id)) {
      //d_qv[id].qv0_0 = (1.0 - LEARNING_RATE) * d_qv[id].qv0_0 + LEARNING_RATE * (*d_reward + DISCOUNT_FACTOR * maxnqv);
      d_qv[id].qv0_0 = (1.0 - LEARNING_RATE) * d_qv[id].qv0_0 + LEARNING_RATE * (d_s[id].delta + DISCOUNT_FACTOR * maxnqv);
      d_qv[id].qv0_1 = (1.0 - LEARNING_RATE) * d_qv[id].qv0_1 + LEARNING_RATE * (-d_s[id].delta + DISCOUNT_FACTOR * maxnqv2);
    } else if ((d_s[id].x == 0) && (d_flipsp[0].delta == id)) {
      //d_qv[id].qv1_0 = (1.0 - LEARNING_RATE) * d_qv[id].qv1_0 + LEARNING_RATE * (*d_reward + DISCOUNT_FACTOR * maxnqv);
      d_qv[id].qv1_0 = (1.0 - LEARNING_RATE) * d_qv[id].qv1_0 + LEARNING_RATE * (d_s[id].delta + DISCOUNT_FACTOR * maxnqv);
      d_qv[id].qv1_1 = (1.0 - LEARNING_RATE) * d_qv[id].qv1_1 + LEARNING_RATE * (-d_s[id].delta + DISCOUNT_FACTOR * maxnqv2);
    } else if (d_flipsp[0].delta != id) {
      //d_qv[id].qv1_1 = (1.0 - LEARNING_RATE) * d_qv[id].qv1_1 + LEARNING_RATE * (*d_reward + DISCOUNT_FACTOR * maxnqv);
      d_qv[id].qv1_1 = (1.0 - LEARNING_RATE) * d_qv[id].qv1_1 + LEARNING_RATE * (d_s[id].delta + DISCOUNT_FACTOR * maxnqv);
      d_qv[id].qv1_0 = (1.0 - LEARNING_RATE) * d_qv[id].qv1_0 + LEARNING_RATE * (-d_s[id].delta + DISCOUNT_FACTOR * maxnqv2);
    } else {
      //d_qv[id].qv0_1 = (1.0 - LEARNING_RATE) * d_qv[id].qv0_1 + LEARNING_RATE * (*d_reward + DISCOUNT_FACTOR * maxnqv);
      d_qv[id].qv0_1 = (1.0 - LEARNING_RATE) * d_qv[id].qv0_1 + LEARNING_RATE * (d_s[id].delta + DISCOUNT_FACTOR * maxnqv);
      d_qv[id].qv0_0 = (1.0 - LEARNING_RATE) * d_qv[id].qv0_0 + LEARNING_RATE * (-d_s[id].delta + DISCOUNT_FACTOR * maxnqv2);
    }
  }

  if ((blockIdx.x == 0) && (threadIdx.x == 0)) {
    printf("%f, %f, %f, %f\n", d_qv[id].qv0_0, d_qv[id].qv0_1, d_qv[id].qv1_0, d_qv[id].qv1_1);
  }
	 
}

__global__
void flip (spin *d_s, spin *d_flipsp, int *d_numflip, float *d_T, float *d_pin, unsigned int *d_seed, int *d_tabu, qv *d_qv) {

  int id, id2;
  float T, p, p2, pin;//SA
  unsigned int h, h2;

  if (threadIdx.x * blockIdx.x == 0) {
    *d_numflip = 0;
  }
  __syncthreads();
  __threadfence();

  id = blockIdx.x * N_PER_BLOCK + threadIdx.x;

  T = *d_T;
  pin = *d_pin;
  h = (((*d_seed + id) >> 16) ^ (*d_seed + id)) * 0x45d9f3b;
  h = ((h >> 16) ^ h) * 0x45d9f3b;
  h = (h >> 16) ^ h;
  h = h % 100 + 1;
  p = h / 100.0;

  h2 = (((*d_seed + id + 1) >> 16) ^ (*d_seed + id + 1)) * 0x45d9f3b;
  h2 = ((h2 >> 16) ^ h2) * 0x45d9f3b;
  h2 = (h2 >> 16) ^ h2;
  h2 = h2 % 100 + 1;
  p2 = h2 / 100.0;
  
  if (id < N) {
    
    //determine
    //if ((d_s[id].delta < 0) && (d_tabu[id] <= 0)) {
    //if (-((d_s[id].delta + pin)/ T) >= log(p)) {
    //if (-((d_s[id].delta) / T) >= log(p)) {

    /* epsilon-greedy */
    if (p <= EPSILON) {
      //random
      if (p2 <= 0.5) {
	//flip
	id2 = atomicAdd(d_numflip, 1);
	//atomicAdd(d_E, d_s[id].delta);
	d_flipsp[id2].x = d_s[id].x;
	d_flipsp[id2].delta = id;
	d_s[id].f = 1;
      
	// d_s[id].x ^= 1;
	// d_s[id].delta = -d_s[id].delta;
      
	d_tabu[id] = TABU_SIZE;
      } else {
	d_tabu[id] -= 1;
	d_s[id].f = 0;
      }
    } else if ((((d_s[id].x == 0) && (d_qv[id].qv0_0 <= d_qv[id].qv0_1)) || ((d_s[id].x == 1) && (d_qv[id].qv1_1 <= d_qv[id].qv1_0))) && (d_tabu[id] <= 0)) {
    
      //flip
      id2 = atomicAdd(d_numflip, 1);
      //atomicAdd(d_E, d_s[id].delta);
      d_flipsp[id2].x = d_s[id].x;
      d_flipsp[id2].delta = id;
      d_s[id].f = 1;
      
      // d_s[id].x ^= 1;
      // d_s[id].delta = -d_s[id].delta;
      
      d_tabu[id] = TABU_SIZE;
    } else {
      d_tabu[id] -= 1;
      d_s[id].f = 0;
    }
  }  
}

__global__
void update (const short int* __restrict__ d_Q, spin *d_s, spin *d_flipsp, int *d_numflip) {
  
  int id;

  id = blockIdx.x * N_PER_BLOCK + threadIdx.x;
  if (id < N) {
    for (int i = 0; i < *d_numflip; i++) {
      d_s[id].delta += (int)((1 - 2 * (int)(d_flipsp[i].x ^ d_s[id].x)) * (int)d_Q[d_flipsp[i].delta * N + id]);
    }
  }  
}

__global__
void update_one (const short int* __restrict__ d_Q, spin *d_s, spin *d_flipsp, long long int *d_E, long long int *d_bestE) {
  
  int id;
  int i = 0;

  id = blockIdx.x * N_PER_BLOCK + threadIdx.x;
  if (id < N) {
    d_s[id].delta += (int)((1 - 2 * (int)(d_flipsp[i].x ^ d_s[id].x)) * (int)d_Q[id]);
    if (id == d_flipsp[i].delta) {
      d_s[id].x ^= 1;
      d_s[id].delta = -d_s[id].delta;
      *d_E -= d_s[id].delta;
      if (*d_E < *d_bestE) {
	*d_bestE = *d_E;
      }
    }
  }  
}
