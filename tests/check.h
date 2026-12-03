// check.h — a tiny test helper, so the project needs no test library.
#pragma once
#include <cmath>
#include <cstdio>

static int g_failures = 0;

#define CHECK(cond)                                                         \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            g_failures++;                                                   \
        }                                                                   \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                               \
    do {                                                                    \
        double _a = (a), _b = (b);                                          \
        if (std::fabs(_a - _b) > (tol)) {                                   \
            std::printf("FAIL %s:%d: %s = %g, expected %g (tol %g)\n",      \
                        __FILE__, __LINE__, #a, _a, _b, (double)(tol));     \
            g_failures++;                                                   \
        }                                                                   \
    } while (0)
