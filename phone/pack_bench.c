// Measures, on the phone, the cost of loading a BEACON model stored in its packed mixed-precision format:
// packed sub-byte weights are unpacked once (at app start) to the INT8 tensors the runtime executes.
// Input: pack_specs.txt, one line per model:  <name> <overhead_bytes> <w1>:<b1> <w2>:<b2> ...
// Output (stdout, CSV): name,packed_kb,int8_kb,unpack_us_median
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static double now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static int cmp(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }

// unpack n signed b-bit values (LSB-first bit stream) into int8
static void unpack(const uint8_t *src, int8_t *dst, long n, int b) {
    if (b == 8) { memcpy(dst, src, n); return; }
    if (b == 4) {
        long i = 0;
        for (; i + 1 < n; i += 2) { uint8_t v = src[i >> 1]; dst[i] = (int8_t)(v << 4) >> 4; dst[i + 1] = (int8_t)v >> 4; }
        if (i < n) dst[i] = (int8_t)(src[i >> 1] << 4) >> 4;
        return;
    }
    if (b == 2) {
        long i = 0;
        for (; i + 3 < n; i += 4) { uint8_t v = src[i >> 2];
            dst[i] = (int8_t)(v << 6) >> 6; dst[i + 1] = (int8_t)(v << 4) >> 6; dst[i + 2] = (int8_t)(v << 2) >> 6; dst[i + 3] = (int8_t)v >> 6; }
        for (; i < n; i++) dst[i] = (int8_t)((src[i >> 2] >> (2 * (i & 3))) << 6) >> 6;
        return;
    }
    uint64_t acc = 0; int nb = 0; long p = 0; const int sh = 64 - b;
    for (long i = 0; i < n; i++) {
        while (nb < b) { acc |= (uint64_t)src[p++] << nb; nb += 8; }
        int64_t v = (int64_t)(acc << sh) >> sh; dst[i] = (int8_t)v; acc >>= b; nb -= b;
    }
}

int main(int argc, char **argv) {
    const char *spec = argc > 1 ? argv[1] : "pack_specs.txt";
    int reps = argc > 2 ? atoi(argv[2]) : 200;
    FILE *f = fopen(spec, "r"); if (!f) { perror(spec); return 1; }
    static char line[1 << 16];
    printf("name,packed_kb,int8_kb,unpack_us_median\n");
    srand(1);
    while (fgets(line, sizeof line, f)) {
        char name[256]; long ovh; int off;
        if (sscanf(line, "%255s %ld%n", name, &ovh, &off) < 2) continue;
        long W[512]; int Bt[512]; int L = 0; char *p = line + off; long w; int b; int k;
        while (L < 512 && sscanf(p, " %ld:%d%n", &w, &b, &k) == 2) { W[L] = w; Bt[L] = b; L++; p += k; }
        long packed = 0, total = 0; long off_l[512];
        for (int i = 0; i < L; i++) { off_l[i] = packed; packed += (W[i] * Bt[i] + 7) / 8; total += W[i]; }
        uint8_t *src = malloc(packed + 8); int8_t *dst = malloc(total + 8);
        for (long i = 0; i < packed + 8; i++) src[i] = rand() & 255;
        double *ts = malloc(sizeof(double) * reps);
        for (int r = -10; r < reps; r++) {
            double t0 = now_us(); long o = 0;
            for (int i = 0; i < L; i++) { unpack(src + off_l[i], dst + o, W[i], Bt[i]); o += W[i]; }
            double t1 = now_us(); if (r >= 0) ts[r] = t1 - t0;
            volatile int8_t sink = dst[(r + 11) % total]; (void)sink;
        }
        qsort(ts, reps, sizeof(double), cmp);
        printf("%s,%.2f,%.2f,%.2f\n", name, (packed + ovh) / 1024.0, (total + ovh) / 1024.0, ts[reps / 2]);
        free(src); free(dst); free(ts);
    }
    return 0;
}
