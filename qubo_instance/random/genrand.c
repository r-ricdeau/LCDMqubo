#include <stdio.h>
#include "myMT.h"
#define N 64
#define MINW -16
#define MAXW 15

int W[N][N];

int main ()
{
  init_by_time();
  for (int i = 0; i < N; i++) {
    W[i][i] = genrand(MINW, MAXW);
    for (int j = i + 1; j < N; j++) {
      W[i][j] = genrand(MINW, MAXW);
      W[j][i] = W[i][j];
    }
  }
  printf("%d %d %d\n", N, MINW, MAXW);
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      printf(" %d", W[i][j]);
    }
    printf("\n");
  }
  return 0;
}
