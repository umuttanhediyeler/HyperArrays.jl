#ifndef HYPERARRAYS_H
#define HYPERARRAYS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HA_LAYOUT_AUTO      0
#define HA_LAYOUT_BLR2      1
#define HA_LAYOUT_HMATRIX   2
#define HA_LAYOUT_H2        3
#define HA_LAYOUT_TT        4
#define HA_LAYOUT_QTT       5
#define HA_LAYOUT_BUTTERFLY 6

int64_t ha_create_dense(const double* data_colmajor, int64_t m, int64_t n, double tol);
int64_t ha_create_fredholm_1d(int64_t n, double domain_len, double tol, int32_t layout_code);
int64_t ha_create_rbf_nd(const double* coords_d_by_n, int64_t d, int64_t n,
                         double sigma, double nugget, double tol);

int32_t ha_matvec(int64_t handle, const double* x, double* y, int64_t n_in, int64_t m_out);
int32_t ha_adjoint_matvec(int64_t handle, const double* x, double* y, int64_t m_in, int64_t n_out);

int32_t ha_solve_certified(int64_t handle, const double* b, double* x, int64_t n,
                           double max_res, double* out_res, int32_t* out_iters);

int32_t ha_get_stats(int64_t handle, int64_t* out_arena_bytes,
                     double* out_rel_err, int32_t* out_layout);

int32_t ha_free(int64_t handle);

#ifdef __cplusplus
}
#endif

#endif
