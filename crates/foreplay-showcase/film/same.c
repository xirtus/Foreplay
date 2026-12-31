// SPDX-License-Identifier: GPL-3.0-only
// The same fall on every machine. C libraries round the last digit of a sine differently, and somebody who tumbles for
// two seconds grows that into another landing: two halves of a shot would not fit. Here every function is worked out in
// double precision and rounded once, which leaves nothing to differ. `powder.sh` loads it before the program.
#define _GNU_SOURCE
#include <math.h>
#define F(n) float n##f(float x){return (float)n((double)x);}
F(sin)F(cos)F(tan)F(asin)F(acos)F(atan)F(exp)F(exp2)F(expm1)F(log)F(log2)F(log10)F(log1p)F(cbrt)F(sinh)F(cosh)F(tanh)F(exp10)
#define G(n) float n##f(float x,float y){return (float)n((double)x,(double)y);}
G(pow)G(atan2)G(hypot)
void sincosf(float x,float*s,float*c){*s=(float)sin((double)x);*c=(float)cos((double)x);}
