// AdderNet 2.0 ResNet-20 accelerator, v3: v2 with fewer LUTs (feature and weight buffers in BRAM,
// explicit adder tree, bias folded into the accumulator start value). 1,024 SADs per cycle.
// Feature maps are stored per channel group and split into 8 banks by x mod 8, so the 4 input
// pixels of one cycle always come from different banks. Weights are double-buffered.
#include "addernet.h"

#define PX 4
#define NB 8
#define BANKD (MAXWORDS / NB)
#define OFD (MAXWORDS / PX)

static inline q_t get_q(const word_t &w, int i) {
#pragma HLS INLINE
    return (q_t)w.range(QB * i + QB - 1, QB * i);
}

static inline int lg2(int v) {
#pragma HLS INLINE
    return v == 1024 ? 10 : v == 256 ? 8 : v == 64 ? 6 : v == 32 ? 5 : v == 16 ? 4 : 3;
}

static void stem(const ap_uint<32> *img, const int *prm, word_t act[3][NB][BANKD]) {
    ap_uint<24> ibuf[1024];
#pragma HLS RESOURCE variable=ibuf core=RAM_1P_BRAM latency=2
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
#pragma HLS DEPENDENCE variable=act inter false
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
            ap_int<44> v = (ap_int<44>)a * mq[l] + bq[l] + (1 << (STEM_SH - 1));
            ap_int<44 - STEM_SH> y = v >> STEM_SH;
            int yc = y < 0 ? 0 : (y > AMAX ? AMAX : (int)y);
            outw.range(QB * l + QB - 1, QB * l) = (q_t)yc;
        }
        if (kp == 8) {
            int a = oy * 32 + ox;
            for (int b = 0; b < NB; b++) {
#pragma HLS UNROLL
                if ((a & (NB - 1)) == b) act[0][b][a >> 3] = outw;
            }
            kp = 0;
            if (ox == 31) { ox = 0; oy++; } else ox++;
        } else kp++;
    }
}

static void load_words(const axiw_t *wts, int base, int from, int to, word_t wbuf[2][LANES][MAXWBUF], int buf) {
LOAD_W:
    for (int i = from; i < to; i++) {
#pragma HLS LOOP_TRIPCOUNT min=0 max=576
#pragma HLS PIPELINE II=1
        axiw_t v = wts[base + i];
        wbuf[buf][i % LANES][i / LANES] = v.range(QB * CI_PAR - 1, 0);
    }
}

static void adder_layer(const int c[13], const int next_w_off, const int next_nw, const axiw_t *wts,
                        const int *prm, word_t act[3][NB][BANKD], ofword_t ofb[PX][OFD],
                        word_t wbuf[2][LANES][MAXWBUF], int &cur) {
    const int cin = c[0], cout = c[1], hin = c[2], hout = c[3], k = c[4], stride = c[5], pad = c[6];
    const int src = c[7], w_off = c[11], p_off = c[12];
    const int cgi = cin / CI_PAR, cgo = cout / LANES, kk = k * k;
    const int inner = kk * cgi;
    const int lgi = lg2(hin), lgo = lg2(hout);
    const int lgplane_i = 2 * lgi, lgplane_o = 2 * lgo;
    const int total = (hout * hout / PX) * inner;

    acc_t fbp[MAXCOUT];
#pragma HLS ARRAY_PARTITION variable=fbp cyclic factor=16

    // FBR subtracts the bias once per kernel tap, so the accumulator starts at -kk*bias
LOAD_FB:
    for (int i = 0; i < cout; i++) {
#pragma HLS LOOP_TRIPCOUNT min=16 max=64
#pragma HLS PIPELINE II=1
        acc_t b = prm[p_off + i];
#if FBR
        fbp[i] = kk == 9 ? (acc_t)(-((b << 3) + b)) : (acc_t)(-b);
#else
        fbp[i] = b;
#endif
    }

CO_GROUP:
    for (int cg = 0; cg < cgo; cg++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4
        // this group's weights are in wbuf[cur]; the next group (or next layer) goes to wbuf[cur ^ 1]
        const int nw = inner * LANES;
        const bool last = (cg == cgo - 1);
        const int pf_base = last ? next_w_off : w_off + (cg + 1) * nw;
        const int pf_n = last ? next_nw : nw;
        const int nxt = cur ^ 1;

        acc_t acc[PX][LANES];
#pragma HLS ARRAY_PARTITION variable=acc complete dim=0
        int ci = 0, kh = 0, kw = 0, ox0 = 0, oy = 0, j = 0;
    SAD:
        for (int n = 0; n < total; n++) {
#pragma HLS LOOP_TRIPCOUNT min=1024 max=2304
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=wbuf inter false
#pragma HLS DEPENDENCE variable=wbuf intra false
            if (n < pf_n) {
                axiw_t v = wts[pf_base + n];
                wbuf[nxt][n % LANES][n / LANES] = v.range(QB * CI_PAR - 1, 0);
            }
            const int iy = oy * stride + kh - pad;
            const bool rowv = (iy >= 0) && (iy < hin);
            const int rowbase = (ci << lgplane_i) + (iy << lgi);

            int pb[PX], pidx[PX];
            bool pv[PX];
#pragma HLS ARRAY_PARTITION variable=pb complete
#pragma HLS ARRAY_PARTITION variable=pidx complete
#pragma HLS ARRAY_PARTITION variable=pv complete
            for (int p = 0; p < PX; p++) {
#pragma HLS UNROLL
                int ix = (ox0 + p) * stride + kw - pad;
                pv[p] = rowv && (ix >= 0) && (ix < hin);
                pb[p] = ix & (NB - 1);
                pidx[p] = pv[p] ? ((rowbase + ix) >> 3) : 0;
            }
            word_t bd[NB];
#pragma HLS ARRAY_PARTITION variable=bd complete
            for (int b = 0; b < NB; b++) {
#pragma HLS UNROLL
                int a = 0;
                for (int p = 0; p < PX; p++) {
#pragma HLS UNROLL
                    if (pb[p] == b) a = pidx[p];
                }
                bd[b] = act[src][b][a];
            }
            word_t xw[PX];
#pragma HLS ARRAY_PARTITION variable=xw complete
            for (int p = 0; p < PX; p++) {
#pragma HLS UNROLL
                xw[p] = pv[p] ? bd[pb[p]] : (word_t)0;
            }

            ofword_t ow[PX];
#pragma HLS ARRAY_PARTITION variable=ow complete
            for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
                word_t ww = wbuf[cur][l][j];
                for (int p = 0; p < PX; p++) {
#pragma HLS UNROLL
                    // |x - w| as one's complement plus a count of the negative differences,
                    // summed in a tree whose adders grow by one bit per level
                    ap_uint<QB> t0[16];
                    ap_uint<1> n0[16];
#pragma HLS ARRAY_PARTITION variable=t0 complete
#pragma HLS ARRAY_PARTITION variable=n0 complete
                    for (int q = 0; q < CI_PAR; q++) {
#pragma HLS UNROLL
                        ap_uint<QB - 1> xu = xw[p].range(QB * q + QB - 2, QB * q);
                        ap_int<QB + 1> d = (ap_int<QB + 1>)xu - get_q(ww, q);
                        bool neg = d[QB];
                        t0[q] = neg ? (ap_uint<QB>)(~d) : (ap_uint<QB>)d;
                        n0[q] = neg;
                    }
                    ap_uint<QB + 1> t1[8];
                    ap_uint<2> n1[8];
                    for (int q = 0; q < 8; q++) {
#pragma HLS UNROLL
                        t1[q] = (ap_uint<QB + 1>)t0[2 * q] + t0[2 * q + 1];
                        n1[q] = (ap_uint<2>)n0[2 * q] + n0[2 * q + 1];
                    }
                    ap_uint<QB + 2> t2[4];
                    ap_uint<3> n2[4];
                    for (int q = 0; q < 4; q++) {
#pragma HLS UNROLL
                        t2[q] = (ap_uint<QB + 2>)t1[2 * q] + t1[2 * q + 1];
                        n2[q] = (ap_uint<3>)n1[2 * q] + n1[2 * q + 1];
                    }
                    ap_uint<QB + 3> t3a = (ap_uint<QB + 3>)t2[0] + t2[1];
                    ap_uint<QB + 3> t3b = (ap_uint<QB + 3>)t2[2] + t2[3];
                    ap_uint<4> n3a = (ap_uint<4>)n2[0] + n2[1];
                    ap_uint<4> n3b = (ap_uint<4>)n2[2] + n2[3];
                    ap_uint<5> nneg = (ap_uint<5>)n3a + n3b;
                    ap_uint<QB + 5> s = (ap_uint<QB + 4>)t3a + t3b;
                    s += nneg;
#if FBR
                    acc_t a = (j == 0 ? fbp[cg * LANES + l] : acc[p][l]) - s;
#else
                    acc_t a = (j == 0 ? (acc_t)0 : acc[p][l]) - s;
#endif
                    acc[p][l] = a;
#if FBR
                    acc_t fin = a;
#else
                    acc_t fin = a + fbp[cg * LANES + l];
#endif
                    of_t o = fin > (acc_t)((1 << (OFW - 1)) - 1) ? (of_t)((1 << (OFW - 1)) - 1)
                           : fin < (acc_t)(-(1 << (OFW - 1))) ? (of_t)(-(1 << (OFW - 1))) : (of_t)fin;
                    ow[p].range(OFW * l + OFW - 1, OFW * l) = o;
                }
            }
            if (j == inner - 1) {
                int oa = (cg << lgplane_o) + (oy << lgo) + ox0;
                for (int p = 0; p < PX; p++) {
#pragma HLS UNROLL
                    ofb[p][oa >> 2] = ow[p];
                }
            }

            if (j == inner - 1) {
                j = 0; ci = 0; kh = 0; kw = 0;
                if (ox0 == hout - PX) { ox0 = 0; oy++; } else ox0 += PX;
            } else {
                j++;
                if (ci == cgi - 1) {
                    ci = 0;
                    if (kw == k - 1) { kw = 0; kh++; } else kw++;
                } else ci++;
            }
        }
        // the 1x1 down-sample layers are shorter than the next group's weight load
        if (total < pf_n) load_words(wts, pf_base, total, pf_n, wbuf, nxt);
        cur = nxt;
    }
}

static void bn_layer(const int c[13], const int *prm, word_t act[3][NB][BANKD], ofword_t ofb[PX][OFD]) {
    const int cout = c[1], hout = c[3], dst = c[8], res = c[9], mode = c[10], p_off = c[12];
    const int lgplane = 2 * lg2(hout);
    const int total = hout * hout * (cout / LANES) / PX;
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
#pragma HLS LOOP_TRIPCOUNT min=64 max=256
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=act inter false
#pragma HLS DEPENDENCE variable=act intra false
        const int a0 = i * PX;
        const int cg = a0 >> lgplane;
        const int hi = (a0 >> 2) & 1;      // the 4 pixels sit in banks 0..3 or 4..7
        const int widx = a0 >> 3;
        word_t rw[PX];
#pragma HLS ARRAY_PARTITION variable=rw complete
        for (int p = 0; p < PX; p++) {
#pragma HLS UNROLL
            word_t r0 = act[res][p][widx], r1 = act[res][4 + p][widx];
            rw[p] = hi ? r1 : r0;
        }
        for (int p = 0; p < PX; p++) {
#pragma HLS UNROLL
            ofword_t ow = ofb[p][i];
            word_t outw;
            for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
                of_t o = ow.range(OFW * l + OFW - 1, OFW * l);
                ap_int<34> v = (ap_int<34>)o * mq[cg * LANES + l] + bq[cg * LANES + l] + (1 << (SH - 1));
                ap_int<34 - SH> y = v >> SH;
                const int lo = mode == 0 ? 0 : QMIN;
                q_t yc = y < lo ? (q_t)lo : (y > AMAX ? (q_t)AMAX : (q_t)y);
                if (mode == 2) {
                    ap_int<QB + 1> r = (ap_int<QB + 1>)yc + get_q(rw[p], l);
                    yc = r < 0 ? (q_t)0 : (r > AMAX ? (q_t)AMAX : (q_t)r);
                }
                outw.range(QB * l + QB - 1, QB * l) = yc;
            }
            if (hi) act[dst][4 + p][widx] = outw;
            else    act[dst][p][widx] = outw;
        }
    }
}

static void fc_layer(const int *prm, word_t act[3][NB][BANKD], int logits[10]) {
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
            int a = cg * 64 + p;
            word_t w = 0;
            for (int b = 0; b < NB; b++) {
#pragma HLS UNROLL
                word_t t = act[FINAL_BANK][b][a >> 3];
                if ((a & (NB - 1)) == b) w = t;
            }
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
#pragma HLS INTERFACE m_axi port=img offset=slave bundle=gmem0 depth=1024 latency=32 num_read_outstanding=32 max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=wts offset=slave bundle=gmem1 depth=16864 latency=32 num_read_outstanding=32 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=prm offset=slave bundle=gmem2 depth=3418 latency=32 num_read_outstanding=32 max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=logits offset=slave bundle=gmem2 depth=10
#pragma HLS INTERFACE s_axilite port=img bundle=ctrl
#pragma HLS INTERFACE s_axilite port=wts bundle=ctrl
#pragma HLS INTERFACE s_axilite port=prm bundle=ctrl
#pragma HLS INTERFACE s_axilite port=logits bundle=ctrl
#pragma HLS INTERFACE s_axilite port=return bundle=ctrl

    static word_t act[3][NB][BANKD];
#pragma HLS ARRAY_PARTITION variable=act complete dim=1
#pragma HLS ARRAY_PARTITION variable=act complete dim=2
#pragma HLS RESOURCE variable=act core=RAM_S2P_BRAM latency=2
    static ofword_t ofb[PX][OFD];
#pragma HLS ARRAY_PARTITION variable=ofb complete dim=1
    static word_t wbuf[2][LANES][MAXWBUF];
#pragma HLS ARRAY_PARTITION variable=wbuf complete dim=2
#pragma HLS RESOURCE variable=wbuf core=RAM_S2P_BRAM latency=2
    int cur = 0;

    stem(img, prm, act);
    load_words(wts, OPS[0][11], 0, OPS[0][4] * OPS[0][4] * (OPS[0][0] / CI_PAR) * LANES, wbuf, 0);
LAYERS:
    for (int l = 0; l < N_OPS; l++) {
        int c[13];
#pragma HLS ARRAY_PARTITION variable=c complete
        for (int i = 0; i < 13; i++) {
#pragma HLS UNROLL
            c[i] = OPS[l][i];
        }
        const int ln = (l + 1 < N_OPS) ? l + 1 : l;
        const int next_w_off = OPS[ln][11];
        const int next_nw = (l + 1 < N_OPS) ? OPS[ln][4] * OPS[ln][4] * (OPS[ln][0] / CI_PAR) * LANES : 0;
        adder_layer(c, next_w_off, next_nw, wts, prm, act, ofb, wbuf, cur);
        bn_layer(c, prm, act, ofb);
    }
    fc_layer(prm, act, logits);
}
