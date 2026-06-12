#include <stdio.h>
#include <time.h>
#include "MT.h"

int main ()
{
  init_genrand((unsigned int)time(NULL));
  for (int i = 0; i < 2000000; i++) {
    printf("%ld\n", genrand_int31() % 255 - 128);
  }
  return 0;
}
