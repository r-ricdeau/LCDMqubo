#include <stdio.h>
#include <stdlib.h>
#include "MT.h"
#include <sys/time.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>

#define CHAOS_SIZE 2000000
#define BTREE_SIZE 1
#define LOG_BTREE_SIZE 1
#define TH_DELTA 1
#define FORGET_RATE 0.99
#define INTER_DECISION_SAMPLING_INTERVAL 5
#define INTER_BIT_SAMPLING_INTERVAL 5

int genrand (int, int);
int slot_machine (int);

int main (int argc, char **argv) {

  init_genrand((unsigned int)time(NULL));

  int th[BTREE_SIZE], trial0[BTREE_SIZE], trial1[BTREE_SIZE];
  float reward0[BTREE_SIZE], reward1[BTREE_SIZE];
  
  int *chaos;
  chaos = (int*)malloc(sizeof(int) * CHAOS_SIZE);

  /* read chaos data */
  std::ifstream ifs(argv[1]);
  std::string s;
  int line = 0;
  while (ifs && getline(ifs, s)) {
    sscanf(s.c_str(), "%d", &chaos[line]);
    line++;
    if (line >= CHAOS_SIZE) break;
  }

  /* init */
  for (int i = 0; i < BTREE_SIZE; i++) {
    th[i] = 0;
    trial0[i] = 1;
    trial1[i] = 1;
    reward0[i] = 0.5;
    reward1[i] = 0.5;
  }

  int id, reward, total_reward = 0, treeIdx;
  float omega;
  for (int j = 0; j < 1000; j++) {
    id = 0;
    treeIdx = 0;
    for (int i = 0; i < LOG_BTREE_SIZE; i++) {
      if (chaos[j * INTER_DECISION_SAMPLING_INTERVAL + i * INTER_BIT_SAMPLING_INTERVAL] < th[treeIdx]) {
	//0
	trial0[treeIdx]++;
	treeIdx += treeIdx + 1;
	printf("zero %d\n", id);
      } else {
	//1
	trial1[treeIdx]++;
	treeIdx += treeIdx + 2;
	id |= 1 << (LOG_BTREE_SIZE - i - 1);
	printf("one %d\n", id);
      }
    }

    reward = slot_machine(id);
    total_reward += reward;

    treeIdx = 0;
    for (int i = 0; i < LOG_BTREE_SIZE; i++) {
      if (reward == 1) {
	if (((id >> (LOG_BTREE_SIZE - i - 1)) & 1) == 0) {
	  reward0[treeIdx] += 1;
	  th[treeIdx] = TH_DELTA + FORGET_RATE * th[treeIdx];
	  treeIdx += treeIdx + 1;
	} else {
	  reward1[treeIdx] += 1;
	  th[treeIdx] = -TH_DELTA + FORGET_RATE * th[treeIdx];
	  treeIdx += treeIdx + 2;
	}
      } else {
	omega = (reward0[treeIdx] / trial0[treeIdx] + reward1[treeIdx] / trial1[treeIdx]) / (2 - (reward0[treeIdx] / trial0[treeIdx] + reward1[treeIdx] / trial1[treeIdx]));
	if (((id >> (LOG_BTREE_SIZE - i - 1)) & 1) == 0) {
	  reward0[treeIdx] += 1;
	  th[treeIdx] = omega + FORGET_RATE * th[treeIdx];
	  treeIdx += treeIdx + 1;
	} else {
	  reward1[treeIdx] += 1;
	  th[treeIdx] = -omega + FORGET_RATE * th[treeIdx];
	  treeIdx += treeIdx + 2;
	}
      }	       
    }    
  }

  printf("reward %d\n", total_reward);
    
  free(chaos);
  
  return 0;
}

int genrand (int a, int b) {
  if (a > b) {
    fprintf(stderr, "Error occured in genrand.\n");
    exit(-1);
  }
  return genrand_int31() % (b - a + 1) + a;
}

int slot_machine (int id) {
  if (id == 0) {
    if (genrand(0, 9) < 3) {
      return 1;
    } else {
      return 0;
    }
  } else {
    if (genrand(0, 9) < 6) {
      return 1;
    } else {
      return 0;
    }
  }  
}
