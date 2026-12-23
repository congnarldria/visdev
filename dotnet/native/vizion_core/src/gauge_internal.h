#ifndef GAUGE_INTERNAL_H
#define GAUGE_INTERNAL_H

#include <stdint.h>

#define GAUGE_PI 3.14159265358979323846
#define GAUGE_TAU 6.28318530717958647692

typedef struct GaugeHit {
    double row;
    double column;
    double amplitude;
    double distance;
} GaugeHit;

typedef struct GaugeBuf {
    double* data;
    int count;
    int capacity;
} GaugeBuf;

int gauge_round_even(double value);
double gauge_sample(const uint8_t* gray, const uint8_t* domain, int width, int height, double x, double y);
int gauge_smooth(double* values, int count, double sigma_px, double step);
int gauge_locate(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double x0, double y0, double x1, double y1,
    double sigma, double threshold, int transition,
    GaugeHit* hits, int capacity, int* written);
int gauge_hit_cmp(const void* left, const void* right);
int gauge_pick(GaugeHit* hits, int count, int select, GaugeHit* out, int* written);
int gauge_unit(double dx, double dy, double* ux, double* uy, double* length);
int gauge_buf_push(GaugeBuf* buf, double x, double y);
int gauge_search_one(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double x0, double y0, double x1, double y1,
    double sigma, double threshold, int transition, int select,
    GaugeHit* picked, int* pick_n);
void gauge_shrink(double x0, double y0, double x1, double y1, double pixels, double* ox0, double* oy0, double* ox1, double* oy1);
int gauge_refit_line(const double* points, int count, double nx, double ny, double* ox, double* oy, double* dx, double* dy, int* used);
void gauge_project(double ox, double oy, double dx, double dy, double x, double y, double* px, double* py);
int gauge_refit_circle(
    const double* points, int count, double row, double col, double radius, double tolerance,
    double* out_row, double* out_col, double* out_radius, double* kept, int* used);
int gauge_ready(const uint8_t* gray, int width, int height, double sigma, double threshold, int transition, int select);
double gauge_measure_sample(
    const uint8_t* gray, const uint8_t* domain, int width, int height,
    double column, double row, int interpolation);
double gauge_profile_sample(const double* band, int count, double x, double y);

#endif
