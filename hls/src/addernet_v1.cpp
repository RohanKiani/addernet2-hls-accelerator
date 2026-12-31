// AdderNet 2.0 ResNet-20 accelerator, v1: one SAD array of 16 output x 16 input channels
// (256 SADs per cycle), used layer by layer. Weights are read from DRAM per output-channel group.
#include "addernet.h"

static inline q_t get_q(const word_t &w, int i) {
#pragma HLS INLINE
    return (q_t)w.range(QB * i + QB - 1, QB * i);
}

// 3x3 conv 3 -> 16 on the int8 image, BN + ReLU, result in bank 0
static void stem(const ap_uint<32> *img, const int *prm, word_t bank[3][MAXWORDS]) {
    ap_uint<24> ibuf[1024];
    ap_int<8> w[LANES][9][3];
#pragma HLS ARRAY_PARTITION variable=w complete dim=1
#pragma HLS ARRAY_PARTITION variable=w complete dim=3
    ap_int<18> mq[LANES];
    int bq[LANES];
#pragma HLS ARRAY_PARTITION variable=mq complete
#pragma HLS ARRAY_PARTITION variable=bq complete

LOAD_IMG:
    for (int i = 0; i < 1024; i++) {
#pragma HLS PIPELINE II=1
        ibuf[i] = img[i].range(23, 0);
    }
LOAD_W:
    for (int i = 0; i < LANES * 27; i++) {
#pragma HLS PIPELINE II=1
        int l = i / 27, r = i % 27;
        w[l][r / 3][r % 3] = prm[STEM_P_OFF + i];
    }
LOAD_MQ:
    for (int i = 0; i < LANES; i++) {
#pragma HLS PIPELINE II=1
        mq[i] = prm[STEM_P_OFF + LANES * 27 + i];
    }
LOAD_BQ:
    for (int i = 0; i < LANES; i++) {
#pragma HLS PIPELINE II=1
        bq[i] = prm[STEM_P_OFF + LANES * 27 + LANES + i];
    }

    ap_int<24> acc[LANES];
#pragma HLS ARRAY_PARTITION variable=acc complete
    int oy = 0, ox = 0, kp = 0;
STEM_MAC:
    for (int n = 0; n < 1024 * 9; n++) {
#pragma HLS PIPELINE II=1
        int kh = kp / 3, kw = kp % 3;
        int iy = oy + kh - 1, ix = ox + kw - 1;
        bool valid = (iy >= 0) && (iy < 32) && (ix >= 0) && (ix < 32);
        ap_uint<24> px = valid ? ibuf[iy * 32 + ix] : (ap_uint<24>)0;
        ap_int<8> x0 = px.range(7, 0), x1 = px.range(15, 8), x2 = px.range(23, 16);
        word_t outw = 0;
        for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
            ap_int<24> p = x0 * w[l][kp][0] + x1 * w[l][kp][1] + x2 * w[l][kp][2];
            ap_int<24> a = (kp == 0 ? (ap_int<24>)0 : acc[l]) + p;
            acc[l] = a;
            ap_int<64> v = (ap_int<64>)a * mq[l] + bq[l] + (1 << (STEM_SH - 1));
            ap_int<64> y = v >> STEM_SH;
            int yc = y < 0 ? 0 : (y > AMAX ? AMAX : (int)y);
            outw.range(QB * l + QB - 1, QB * l) = (q_t)yc;
        }
        if (kp == 8) {
            bank[0][oy * 32 + ox] = outw;
            kp = 0;
            if (ox == 31) { ox = 0; oy++; } else ox++;
        } else kp++;
    }
}

// OF[pix][co] = sum over kernel positions of ( -sum_ci |X - Wc| - FBp[co] )
static void adder_layer(const int c[13], const axiw_t *wts, const int *prm,
                        word_t bank[3][MAXWORDS], ofword_t ofb[MAXWORDS]) {
    const int cin = c[0], cout = c[1], hin = c[2], hout = c[3], k = c[4], stride = c[5], pad = c[6];
    const int src = c[7], w_off = c[11], p_off = c[12];
    const int cgi = cin / CI_PAR, cgo = cout / LANES, kk = k * k;
    const int inner = kk * cgi;
    const int total = hout * hout * inner;

    word_t wbuf[LANES][MAXWBUF];
#pragma HLS ARRAY_PARTITION variable=wbuf complete dim=1
#pragma HLS RESOURCE variable=wbuf core=RAM_2P_LUTRAM
    int fbp[MAXCOUT];
#pragma HLS ARRAY_PARTITION variable=fbp cyclic factor=16

LOAD_FB:
    for (int i = 0; i < cout; i++) {
#pragma HLS LOOP_TRIPCOUNT min=16 max=64
#pragma HLS PIPELINE II=1
        fbp[i] = prm[p_off + i];
    }

CO_GROUP:
    for (int cg = 0; cg < cgo; cg++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4
        const int nw = inner * LANES;
        const int base = w_off + cg * nw;
    LOAD_W:
        for (int i = 0; i < nw; i++) {
#pragma HLS LOOP_TRIPCOUNT min=16 max=576
#pragma HLS PIPELINE II=1
            axiw_t v = wts[base + i];
            wbuf[i % LANES][i / LANES] = v.range(QB * CI_PAR - 1, 0);
        }

        acc_t acc[LANES];
#pragma HLS ARRAY_PARTITION variable=acc complete
        int ci = 0, kh = 0, kw = 0, ox = 0, oy = 0, j = 0;
    SAD:
        for (int n = 0; n < total; n++) {
#pragma HLS LOOP_TRIPCOUNT min=4096 max=9216
#pragma HLS PIPELINE II=1
            int iy = oy * stride + kh - pad, ix = ox * stride + kw - pad;
            bool valid = (iy >= 0) && (iy < hin) && (ix >= 0) && (ix < hin);
            word_t xw = valid ? bank[src][(iy * hin + ix) * cgi + ci] : (word_t)0;
            ofword_t ow;
            for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
                word_t ww = wbuf[l][j];
                // X >= 0 always (ReLU output). |d| is computed as (d xor sign) + sign,
                // and the +sign terms are added once as a count.
                ap_uint<QB + 5> s = 0;
                ap_uint<5> nneg = 0;
                for (int q = 0; q < CI_PAR; q++) {
#pragma HLS UNROLL
                    ap_uint<QB - 1> xu = xw.range(QB * q + QB - 2, QB * q);
                    ap_int<QB + 1> d = (ap_int<QB + 1>)xu - get_q(ww, q);
                    bool neg = d[QB];
                    ap_uint<QB> ad = neg ? (ap_uint<QB>)(~d) : (ap_uint<QB>)d;
                    s += ad;
                    nneg += neg;
                }
                s += nneg;
                acc_t a = (j == 0 ? (acc_t)0 : acc[l]) - s;
#if FBR
                if (ci == cgi - 1) a -= fbp[cg * LANES + l];
#endif
                acc[l] = a;
#if FBR
                acc_t fin = a;
#else
                acc_t fin = a + fbp[cg * LANES + l];
#endif
                of_t o = fin > (acc_t)((1 << (OFW - 1)) - 1) ? (of_t)((1 << (OFW - 1)) - 1)
                       : fin < (acc_t)(-(1 << (OFW - 1))) ? (of_t)(-(1 << (OFW - 1))) : (of_t)fin;
                ow.range(OFW * l + OFW - 1, OFW * l) = o;
            }
            if (j == inner - 1) ofb[(oy * hout + ox) * cgo + cg] = ow;

            if (j == inner - 1) {
                j = 0; ci = 0; kh = 0; kw = 0;
                if (ox == hout - 1) { ox = 0; oy++; } else ox++;
            } else {
                j++;
                if (ci == cgi - 1) {
                    ci = 0;
                    if (kw == k - 1) { kw = 0; kh++; } else kw++;
                } else ci++;
            }
        }
    }
}

// mode 0: BN + ReLU, 1: BN only (down-sample branch), 2: BN + residual + ReLU
static void bn_layer(const int c[13], const int *prm, word_t bank[3][MAXWORDS], ofword_t ofb[MAXWORDS]) {
    const int cout = c[1], hout = c[3], dst = c[8], res = c[9], mode = c[10], p_off = c[12];
    const int cgo = cout / LANES, total = hout * hout * cgo;
    ap_int<18> mq[MAXCOUT];
    int bq[MAXCOUT];
#pragma HLS ARRAY_PARTITION variable=mq cyclic factor=16
#pragma HLS ARRAY_PARTITION variable=bq cyclic factor=16
LOAD_MQ:
    for (int i = 0; i < cout; i++) {
#pragma HLS LOOP_TRIPCOUNT min=16 max=64
#pragma HLS PIPELINE II=1
        mq[i] = prm[p_off + cout + i];
    }
LOAD_BQ:
    for (int i = 0; i < cout; i++) {
#pragma HLS LOOP_TRIPCOUNT min=16 max=64
#pragma HLS PIPELINE II=1
        bq[i] = prm[p_off + 2 * cout + i];
    }
BN:
    for (int i = 0; i < total; i++) {
#pragma HLS LOOP_TRIPCOUNT min=256 max=1024
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=bank inter false
        int cg = i & (cgo - 1);
        ofword_t ow = ofb[i];
        word_t rw = bank[res][i];
        word_t outw;
        for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
            of_t o = ow.range(OFW * l + OFW - 1, OFW * l);
            ap_int<48> v = (ap_int<48>)o * mq[cg * LANES + l] + bq[cg * LANES + l] + (1 << (SH - 1));
            ap_int<48> y48 = v >> SH;
            int y = y48 > 1024 ? 1024 : (y48 < -1024 ? -1024 : (int)y48);
            if (mode == 0) {
                y = y < 0 ? 0 : (y > AMAX ? AMAX : y);
            } else if (mode == 1) {
                y = y < QMIN ? QMIN : (y > AMAX ? AMAX : y);
            } else {
                y = y < QMIN ? QMIN : (y > AMAX ? AMAX : y);
                y = y + (int)get_q(rw, l);
                y = y < 0 ? 0 : (y > AMAX ? AMAX : y);
            }
            outw.range(QB * l + QB - 1, QB * l) = (q_t)y;
        }
        bank[dst][i] = outw;
    }
}

// global average pool as a sum (1/64 is folded into the FC weights), then FC 64 -> 10
static void fc_layer(const int *prm, word_t bank[3][MAXWORDS], int logits[10]) {
    int pool[64];
#pragma HLS ARRAY_PARTITION variable=pool cyclic factor=16
#pragma HLS RESOURCE variable=pool core=RAM_2P_LUTRAM
POOL_CG:
    for (int cg = 0; cg < 4; cg++) {
        int acc[LANES];
#pragma HLS ARRAY_PARTITION variable=acc complete
    POOL:
        for (int p = 0; p < 64; p++) {
#pragma HLS PIPELINE II=1
            word_t w = bank[FINAL_BANK][p * 4 + cg];
            for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
                acc[l] = (p == 0 ? 0 : acc[l]) + (int)get_q(w, l);
                if (p == 63) pool[cg * LANES + l] = acc[l];
            }
        }
    }
FC:
    for (int o = 0; o < 10; o++) {
        int s = prm[FC_P_OFF + 640 + o];
        for (int f = 0; f < 64; f++) {
#pragma HLS PIPELINE II=1
            s += prm[FC_P_OFF + o * 64 + f] * pool[f];
        }
        logits[o] = s;
    }
}

void addernet(const ap_uint<32> *img, const axiw_t *wts, const int *prm, int logits[10]) {
#pragma HLS INTERFACE m_axi port=img offset=slave bundle=gmem0 depth=1024 num_read_outstanding=2 max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=wts offset=slave bundle=gmem1 depth=16864 num_read_outstanding=4 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=prm offset=slave bundle=gmem2 depth=3418 num_read_outstanding=2 max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=logits offset=slave bundle=gmem2 depth=10
#pragma HLS INTERFACE s_axilite port=img bundle=ctrl
#pragma HLS INTERFACE s_axilite port=wts bundle=ctrl
#pragma HLS INTERFACE s_axilite port=prm bundle=ctrl
#pragma HLS INTERFACE s_axilite port=logits bundle=ctrl
#pragma HLS INTERFACE s_axilite port=return bundle=ctrl

    static word_t bank[3][MAXWORDS];
#pragma HLS ARRAY_PARTITION variable=bank complete dim=1
    static ofword_t ofb[MAXWORDS];

    stem(img, prm, bank);
LAYERS:
    for (int l = 0; l < N_OPS; l++) {
        int c[13];
#pragma HLS ARRAY_PARTITION variable=c complete
        for (int i = 0; i < 13; i++) {
#pragma HLS UNROLL
            c[i] = OPS[l][i];
        }
        adder_layer(c, wts, prm, bank, ofb);
        bn_layer(c, prm, bank, ofb);
    }
    fc_layer(prm, bank, logits);
}
