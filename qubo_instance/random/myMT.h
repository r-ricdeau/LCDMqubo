#include "MT.h"
#include <stdlib.h>
#include <time.h>

int genrand (int a, int b) //[a, b]
{
  if (a > b) {
    fprintf(stderr, "Error occured in genrand.\n");
    exit(-1);
  }
  return genrand_int31() % (b - a + 1) + a;
}

void init_by_time () {
  init_genrand((unsigned int)time(NULL));
}

double genrandreal () {
  return genrand_real1();
}
