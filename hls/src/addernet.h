#pragma once
#include <ap_int.h>
#include "net_cfg.h"

// QB:  quantization bits. Weights are in [-2^(QB-1), 2^(QB-1)-1], ReLU outputs in [0, 2^(QB-1)-1]
// OFW: width of the stored adder output (OF)
// FBR: 1 = fused bias removal, 0 = baseline (W_bias added back, needs a wider OFW)
#ifndef QB
#define QB 6
#endif
#ifndef OFW
#define OFW 11
#endif
#ifndef FBR
#define FBR 1
#endif

#define LANES 16                 // output channels per cycle
#define CI_PAR 16                // input channels per word
#define MAXWORDS 1024            // largest feature map: 32*32 pixels x 1 group of 16 channels
#define MAXCOUT 64
#define MAXWBUF (9 * 4)          // weight words per lane for one output-channel group
#define SH 16
#define STEM_SH (QB > 6 ? 22 : 24)

#define AMAX ((1 << (QB - 1)) - 1)
#define QMIN (-(1 << (QB - 1)))

typedef ap_int<QB> q_t;
typedef ap_uint<QB * CI_PAR> word_t;
typedef ap_int<OFW> of_t;
typedef ap_uint<OFW * LANES> ofword_t;
typedef ap_int<24> acc_t;
typedef ap_uint<128> axiw_t;

void addernet(const ap_uint<32> *img, const axiw_t *wts, const int *prm, int logits[10]);
