// Checks the kernel logits against golden_logits.bin from export_hls.py (must match exactly).
// usage: tb <data_dir> [n_images] [first_image]
// Plain C on purpose: the co-simulation testbench instrumentation hangs on STL code.
#include <stdio.h>
#include <stdlib.h>
#include "addernet.h"

static long file_size(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return n;
}

static void *read_file(const char *dir, const char *name, long *bytes) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    long n = file_size(path);
    if (n < 0) {
        printf("cannot open %s\n", path);
        exit(2);
    }
    void *buf = malloc(n);
    FILE *f = fopen(path, "rb");
    if (fread(buf, 1, n, f) != (size_t)n) {
        printf("short read on %s\n", path);
        exit(2);
    }
    fclose(f);
    if (bytes) *bytes = n;
    return buf;
}

static axiw_t wts[N_WORDS];
static ap_uint<32> img[1024];

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : ".";
    int nimg = argc > 2 ? atoi(argv[2]) : 1;
    int first = argc > 3 ? atoi(argv[3]) : 0;

    long wbytes, pbytes, lbytes;
    unsigned char *wraw = (unsigned char *)read_file(dir, "weights.bin", &wbytes);
    int *prm = (int *)read_file(dir, "params.bin", &pbytes);
    unsigned int *imgs = (unsigned int *)read_file(dir, "images.bin", NULL);
    int *labels = (int *)read_file(dir, "labels.bin", &lbytes);
    int *gold = (int *)read_file(dir, "golden_logits.bin", NULL);
    if (wbytes / 16 != N_WORDS || pbytes / 4 != N_PARAMS) {
        printf("data does not match net_cfg.h\n");
        return 2;
    }
    if (first + nimg > lbytes / 4) nimg = lbytes / 4 - first;

    for (int i = 0; i < N_WORDS; i++) {
        axiw_t v = 0;
        for (int b = 15; b >= 0; b--) v = (v << 8) | wraw[i * 16 + b];
        wts[i] = v;
    }

    int mismatches = 0, correct = 0;
    for (int n = first; n < first + nimg; n++) {
        for (int i = 0; i < 1024; i++) img[i] = imgs[n * 1024 + i];
        int logits[10];
        addernet(img, wts, prm, logits);
        int best = 0, same = 1;
        for (int o = 0; o < 10; o++) {
            if (logits[o] > logits[best]) best = o;
            if (logits[o] != gold[n * 10 + o]) same = 0;
        }
        if (!same) {
            mismatches++;
            printf("image %d does not match the golden logits\n", n);
        }
        correct += (best == labels[n]);
    }
    printf("RESULT images=%d mismatches=%d correct=%d accuracy=%.2f%%\n",
           nimg, mismatches, correct, 100.0 * correct / nimg);
    return mismatches ? 1 : 0;
}
