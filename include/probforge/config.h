// Configuration header for ProbForge library

#ifndef CONFIG_H
#define CONFIG_H

// Iteration ceiling for the incomplete beta and gamma continued fractions. They
// need on the order of sqrt(shape) terms, and return NaN rather than a truncated
// value if they reach it.
constexpr unsigned int MAX_ITER = 10000000;
// Convergence tolerance for those fractions, two ULP of 1.
constexpr double EPS = 4.5e-16;
// Floor that keeps Lentz's method from dividing by an exact zero.
constexpr double FPMIN = 1e-300;

#endif // CONFIG_H
