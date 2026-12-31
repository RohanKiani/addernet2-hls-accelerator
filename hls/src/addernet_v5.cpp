// AdderNet 2.0 ResNet-20 accelerator, v5: v4 with the first adder-tree level packed 8 additions
// per DSP (no guard bits, carries recovered in LUTs). 1,024 SADs per cycle.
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

#define NS (PX * LANES)

// Registered copy (as hls::reg). AddSub_DSP cannot be given a latency in HLS 2019.1, so this puts
// each packed tree level in its own clock cycle.
template <class T>
static T dsp_reg(T in) {
#pragma HLS INLINE off
#pragma HLS INTERFACE ap_none port=return register
    return in;
}

// One 48-bit DSP48E2 adder doing 48/W independent additions of (W-1)-bit fields. Each result
// field is one bit wider than its inputs, so no carry crosses into the next field.
template <int W, int N>
static void packed_add(const ap_uint<W - 1> a[N], const ap_uint<W - 1> b[N], ap_uint<W> r[N]) {
#pragma HLS INLINE
    const int F = 48 / W;
    for (int g = 0; g < (N + F - 1) / F; g++) {
#pragma HLS UNROLL
        ap_uint<48> pa = 0, pb = 0;
        for (int f = 0; f < F; f++) {
#pragma HLS UNROLL
            if (g * F + f < N) {
                pa.range(W * f + W - 2, W * f) = a[g * F + f];
                pb.range(W * f + W - 2, W * f) = b[g * F + f];
            }
        }
        ap_uint<48> sum = pa + pb;
#pragma HLS RESOURCE variable=sum core=AddSub_DSP
        ap_uint<48> pr = dsp_reg(sum);
        for (int f = 0; f < F; f++) {
#pragma HLS UNROLL
            if (g * F + f < N) r[g * F + f] = pr.range(W * f + W - 1, W * f);
        }
    }
}

// Level 1 at 8 additions per DSP: eight QB-bit fields fill the 48-bit adder with no guard bits.
// A carry out of field k leaks into field k+1; it is recovered from the MSBs with one LUT
// (c = a5&b5 | (a5^b5)&~r5) and becomes bit QB of that field's sum. The leaked carries are
// counted in nleak[] and removed later. One DSP holds one whole 16-term tree.
#if !FBR || QB != 6
#error "v5 needs FBR=1 and QB=6 (8 x 6-bit fields = 48 bits)"
#endif
static void packed_add8(const ap_uint<QB> a[NS * 8], const ap_uint<QB> b[NS * 8],
                        ap_uint<QB + 1> r[NS * 8], ap_uint<3> nleak[NS]) {
#pragma HLS INLINE
    for (int g = 0; g < NS; g++) {
#pragma HLS UNROLL
        ap_uint<48> pa = 0, pb = 0;
        for (int f = 0; f < 8; f++) {
#pragma HLS UNROLL
            pa.range(QB * f + QB - 1, QB * f) = a[g * 8 + f];
            pb.range(QB * f + QB - 1, QB * f) = b[g * 8 + f];
        }
        ap_uint<48> sum = pa + pb;
#pragma HLS RESOURCE variable=sum core=AddSub_DSP
        ap_uint<48> pr = dsp_reg(sum);
        ap_uint<QB> ra[8];
        ap_uint<1> ca[8];
        for (int f = 0; f < 8; f++) {
#pragma HLS UNROLL
            ra[f] = pr.range(QB * f + QB - 1, QB * f);
            // MSBs of the operands, delayed to line up with the registered DSP output
            bool a5 = dsp_reg((ap_uint<1>)a[g * 8 + f][QB - 1]);
            bool b5 = dsp_reg((ap_uint<1>)b[g * 8 + f][QB - 1]);
            ca[f] = (a5 & b5) | ((a5 ^ b5) & !ra[f][QB - 1]);
        }
        ap_uint<3> nl = 0;
        for (int f = 0; f < 8; f++) {
#pragma HLS UNROLL
            r[g * 8 + f] = ((ap_uint<QB + 1>)ca[f] << QB) | ra[f];
            if (f < 7) nl += ca[f] ? 0 : 1;  // carries not leaked
        }
        nleak[g] = nl;
    }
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
        // + 7 * inner: level-1 carry correction (see packed_add8), one -7 per SAD iteration
        fbp[i] = (kk == 9 ? (acc_t)(-((b << 3) + b)) : (acc_t)(-b)) + (acc_t)(7 * inner);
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

            // |x - w| in LUTs (one's complement plus a count of the negative differences);
            // the 64 adder trees of 16 terms are packed into DSP48E2 adders, level by level
            ap_uint<QB> t0a[NS * 8], t0b[NS * 8];
            ap_uint<5> nneg[NS];
#pragma HLS ARRAY_PARTITION variable=t0a complete
#pragma HLS ARRAY_PARTITION variable=t0b complete
#pragma HLS ARRAY_PARTITION variable=nneg complete
            for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
                word_t ww = wbuf[cur][l][j];
                for (int p = 0; p < PX; p++) {
#pragma HLS UNROLL
                    const int sd = l * PX + p;
                    ap_uint<5> nc = 0;
                    for (int q = 0; q < CI_PAR; q++) {
#pragma HLS UNROLL
                        ap_uint<QB - 1> xu = xw[p].range(QB * q + QB - 2, QB * q);
                        ap_int<QB + 1> d = (ap_int<QB + 1>)xu - get_q(ww, q);
                        bool neg = d[QB];
                        ap_uint<QB> t = neg ? (ap_uint<QB>)(~d) : (ap_uint<QB>)d;
                        if (q & 1) t0b[sd * 8 + q / 2] = t; else t0a[sd * 8 + q / 2] = t;
                        nc += neg;
                    }
                    nneg[sd] = nc;
                }
            }
            ap_uint<QB + 1> t1[NS * 8], t1a[NS * 4], t1b[NS * 4];
            ap_uint<QB + 2> t2[NS * 4], t2a[NS * 2], t2b[NS * 2];
            ap_uint<QB + 3> t3[NS * 2], t3a[NS], t3b[NS];
            ap_uint<QB + 4> t4[NS], t4n[NS];
            ap_uint<QB + 5> sad[NS];
#pragma HLS ARRAY_PARTITION variable=t1 complete
#pragma HLS ARRAY_PARTITION variable=t1a complete
#pragma HLS ARRAY_PARTITION variable=t1b complete
#pragma HLS ARRAY_PARTITION variable=t2 complete
#pragma HLS ARRAY_PARTITION variable=t2a complete
#pragma HLS ARRAY_PARTITION variable=t2b complete
#pragma HLS ARRAY_PARTITION variable=t3 complete
#pragma HLS ARRAY_PARTITION variable=t3a complete
#pragma HLS ARRAY_PARTITION variable=t3b complete
#pragma HLS ARRAY_PARTITION variable=t4 complete
#pragma HLS ARRAY_PARTITION variable=t4n complete
#pragma HLS ARRAY_PARTITION variable=sad complete
            ap_uint<3> nl1[NS];
#pragma HLS ARRAY_PARTITION variable=nl1 complete
            packed_add8(t0a, t0b, t1, nl1);
            for (int i = 0; i < NS * 4; i++) {
#pragma HLS UNROLL
                t1a[i] = t1[2 * i]; t1b[i] = t1[2 * i + 1];
            }
            packed_add<QB + 2, NS * 4>(t1a, t1b, t2);
            for (int i = 0; i < NS * 2; i++) {
#pragma HLS UNROLL
                t2a[i] = t2[2 * i]; t2b[i] = t2[2 * i + 1];
            }
            packed_add<QB + 3, NS * 2>(t2a, t2b, t3);
            for (int i = 0; i < NS; i++) {
#pragma HLS UNROLL
                t3a[i] = t3[2 * i]; t3b[i] = t3[2 * i + 1];
            }
            packed_add<QB + 4, NS>(t3a, t3b, t4);
            for (int i = 0; i < NS; i++) {
#pragma HLS UNROLL
                t4n[i] = nneg[i] + nl1[i];  // tree sum = t4 + nneg + nl1 - 7; the -7 is in fbp
            }
            packed_add<QB + 5, NS>(t4, t4n, sad);

            ofword_t ow[PX];
#pragma HLS ARRAY_PARTITION variable=ow complete
            for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
                for (int p = 0; p < PX; p++) {
#pragma HLS UNROLL
                    const ap_uint<QB + 5> s = sad[l * PX + p];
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
