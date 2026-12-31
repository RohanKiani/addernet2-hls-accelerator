// Testbench for C simulation and C/RTL co-simulation. Plain C: the co-simulation
// instrumentation hangs on STL code. usage: tb_cosim <data_dir> [n_images]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "addernet.h"

static unsigned char wraw[N_WORDS * 16];
static int prm[N_PARAMS];
static unsigned int imgs[16 * 1024];
static int labels[16];
static int gold[16 * 10];
static axiw_t wts[N_WORDS];
static ap_uint<32> img[1024];

static int read_file(const char *dir, const char *name, void *buf, size_t elem, size_t n) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { printf("cannot open %s\n", path); return -1; }
    size_t r = fread(buf, elem, n, f);
    fclose(f);
    return (int)r;
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : ".";
    int nimg = argc > 2 ? atoi(argv[2]) : 1;
    if (nimg > 16) nimg = 16;
    if (read_file(dir, "weights.bin", wraw, 1, sizeof(wraw)) != (int)sizeof(wraw)) return 2;
    if (read_file(dir, "params.bin", prm, 4, N_PARAMS) != N_PARAMS) return 2;
    if (read_file(dir, "images.bin", imgs, 4, nimg * 1024) != nimg * 1024) return 2;
    read_file(dir, "labels.bin", labels, 4, nimg);
    read_file(dir, "golden_logits.bin", gold, 4, nimg * 10);
    for (int i = 0; i < N_WORDS; i++) {
        axiw_t v = 0;
        for (int b = 15; b >= 0; b--) v = (v << 8) | wraw[i * 16 + b];
        wts[i] = v;
    }
    int mism = 0;
    for (int n = 0; n < nimg; n++) {
        for (int i = 0; i < 1024; i++) img[i] = imgs[n * 1024 + i];
        int logits[10];
        addernet(img, wts, prm, logits);
        for (int o = 0; o < 10; o++)
            if (logits[o] != gold[n * 10 + o]) mism++;
        printf("img %d logits:", n);
        for (int o = 0; o < 10; o++) printf(" %d", logits[o]);
        printf("  label %d\n", labels[n]);
    }
    printf("RESULT images=%d bit_exact_mismatches=%d\n", nimg, mism);
    return mism ? 1 : 0;
}
