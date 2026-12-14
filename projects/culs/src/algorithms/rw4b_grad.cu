#include "algorithms/rw4b_grad.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "common.h"

namespace rw4b {

static constexpr int kGradBlock = 256;
static constexpr float kTauFo = 0.10f;
static constexpr float kStepClip = 0.35f;

// ---------------- Device smooth math helpers ----------------

__device__ inline float softplusF(float x, float tau) {
    float z = x / tau;
    if (z > 20.0f) return x;
    if (z < -20.0f) return 0.0f;
    return tau * log1pf(expf(z));
}

__device__ inline float sigmoidF(float x, float tau) {
    float z = x / tau;
    if (z > 20.0f) return 1.0f;
    if (z < -20.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-z));
}

__device__ inline float lse2W(float a, float b, float gamma, float & w0, float & w1) {
    float m = a >= b ? a : b;
    float e0 = expf((a - m) / gamma);
    float e1 = expf((b - m) / gamma);
    float s = e0 + e1;
    w0 = e0 / s;
    w1 = e1 / s;
    return m + gamma * logf(s);
}

__device__ inline float dualSlopeLoadSmoothF(float ef, float tauFo, float fDrive, float wLow) {
    return wLow * softplusF(ef - 1.0f, tauFo) + (1.0f - wLow) * softplusF(ef - fDrive, tauFo);
}

__device__ inline float dualSlopeLoadDerivF(float ef, float tauFo, float fDrive, float wLow) {
    return wLow * sigmoidF(ef - 1.0f, tauFo) + (1.0f - wLow) * sigmoidF(ef - fDrive, tauFo);
}

__device__ inline float dualSlopeLoadHardF(float ef, float fDrive, float wLow) {
    float l1 = ef > 1.0f ? (ef - 1.0f) : 0.0f;
    float l2 = ef > fDrive ? (ef - fDrive) : 0.0f;
    return wLow * l1 + (1.0f - wLow) * l2;
}

__device__ inline void readLitSmooth(int lit, int nPIs, float piAlpha, float tauFo,
                                     float fDrive, float wLow, bool piPhaseAware,
                                     const float * d_expFo, const float * d_arr, const float * d_slew,
                                     float & aOut, float & sOut) {
    int u = lit >> 1;
    if (u == 0) {
        aOut = 0.0f;
        sOut = 0.0f;
        return;
    }
    if (u <= nPIs) {
        if (piPhaseAware && (lit & 1)) {
            float ld = dualSlopeLoadSmoothF(d_expFo[u], tauFo, fDrive, wLow);
            aOut = piAlpha * ld;
            sOut = ld;
        } else {
            aOut = 0.0f;
            sOut = 0.0f;
        }
        return;
    }
    aOut = d_arr[u];
    sOut = d_slew[u];
}

__device__ inline void readLitHard(int lit, int nPIs, float piAlpha,
                                   float fDrive, float wLow, bool piPhaseAware,
                                   const float * d_expFo, const float * d_arr, const float * d_slew,
                                   float & aOut, float & sOut) {
    int u = lit >> 1;
    if (u == 0) {
        aOut = 0.0f;
        sOut = 0.0f;
        return;
    }
    if (u <= nPIs) {
        if (piPhaseAware && (lit & 1)) {
            float ld = dualSlopeLoadHardF(d_expFo[u], fDrive, wLow);
            aOut = piAlpha * ld;
            sOut = ld;
        } else {
            aOut = 0.0f;
            sOut = 0.0f;
        }
        return;
    }
    aOut = d_arr[u];
    sOut = d_slew[u];
}

__device__ inline void addLitGrad(int lit, int nPIs, bool piPhaseAware, float ga, float gs,
                                  float * d_gArr, float * d_gSlew,
                                  float * d_gPiNegArr, float * d_gPiNegSlew) {
    int u = lit >> 1;
    if (u == 0) return;
    if (u <= nPIs) {
        if (piPhaseAware && (lit & 1)) {
            if (ga != 0.0f) atomicAdd(&d_gPiNegArr[u], ga);
            if (gs != 0.0f) atomicAdd(&d_gPiNegSlew[u], gs);
        }
        return;
    }
    if (ga != 0.0f) atomicAdd(&d_gArr[u], ga);
    if (gs != 0.0f) atomicAdd(&d_gSlew[u], gs);
}

// ---------------- Kernel 1: Softmax & Expected Fanout CSR Aggregation ----------------

__global__ void k_init_exp_fo(int nObjs, const int * d_foBase, float * d_expFo) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= nObjs) return;
    d_expFo[u] = static_cast<float>(d_foBase[u]);
}

__global__ void k_softmax_and_exp_fo(
    int M, int maxK, float tauP,
    const int * d_candCount, const float * d_logits,
    const int * d_foDeltaOffset, const int * d_foDeltaNode, const int * d_foDeltaVal,
    float * d_prob, float * d_expFo) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    int K = d_candCount[m];
    int base = m * maxK;

    float maxZ = d_logits[base];
    for (int k = 1; k < K; ++k) {
        float z = d_logits[base + k];
        if (z > maxZ) maxZ = z;
    }
    float sumE = 0.0f;
    float ex[kGradMaxK];
    for (int k = 0; k < K; ++k) {
        ex[k] = expf((d_logits[base + k] - maxZ) / tauP);
        sumE += ex[k];
    }
    for (int k = 0; k < K; ++k) {
        float pk = ex[k] / sumE;
        d_prob[base + k] = pk;
        if (k > 0 && pk > 0.0f) {
            int st = d_foDeltaOffset[base + k];
            int ed = d_foDeltaOffset[base + k + 1];
            for (int e = st; e < ed; ++e) {
                int u = d_foDeltaNode[e];
                float dv = static_cast<float>(d_foDeltaVal[e]) * pk;
                atomicAdd(&d_expFo[u], dv);
            }
        }
    }
    for (int k = K; k < maxK; ++k) d_prob[base + k] = 0.0f;
}

// Discrete version for multi-threshold line search (sets p_{m,k*} = 1 if prob >= theta, else p_{m,0} = 1)
__global__ void k_discretize_and_exp_fo(
    int M, int maxK, float theta,
    const int * d_candCount, const float * d_prob, const int * d_candDeltaAnd,
    const int * d_foDeltaOffset, const int * d_foDeltaNode, const int * d_foDeltaVal,
    int * d_discChoice, float * d_expFo, int * d_totalDeltaAnd) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    int K = d_candCount[m];
    int base = m * maxK;

    int bestK = 0;
    float bestP = d_prob[base];
    for (int k = 1; k < K; ++k) {
        if (d_prob[base + k] > bestP) {
            bestP = d_prob[base + k];
            bestK = k;
        }
    }
    if (bestK > 0 && bestP < theta) bestK = 0;
    d_discChoice[m] = bestK;

    if (bestK > 0) {
        atomicAdd(d_totalDeltaAnd, d_candDeltaAnd[base + bestK]);
        int st = d_foDeltaOffset[base + bestK];
        int ed = d_foDeltaOffset[base + bestK + 1];
        for (int e = st; e < ed; ++e) {
            atomicAdd(&d_expFo[d_foDeltaNode[e]], static_cast<float>(d_foDeltaVal[e]));
        }
    }
}

// ---------------- Kernel 2: Levelized Smooth Micro-Subgraph Forward ----------------

__global__ void k_fwd_level(
    int startId, int count, int nPIs, int maxK,
    float alpha, float piAlpha, float beta, float gamma, float gammaS, float tauFo,
    float fDrive, float wLow, bool piPhaseAware,
    const int * d_f0, const int * d_f1, const int * d_isRegionRoot,
    const int * d_candCount, const int * d_candWireLit, const int * d_candNumGates,
    const SubGate * d_candSubGates, const float * d_prob, const float * d_expFo,
    float * d_arr, float * d_slew, float * d_slewIn, float * d_fwdW,
    float * d_candArr, float * d_candOutSlew, float * d_candRootInSlew, float * d_candFwdW) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    int v = startId + idx;
    int m = d_isRegionRoot[v];
    float ldV = dualSlopeLoadSmoothF(d_expFo[v], tauFo, fDrive, wLow);

    if (m < 0) {
        float a0, s0, a1, s1;
        readLitSmooth(d_f0[v], nPIs, piAlpha, tauFo, fDrive, wLow, piPhaseAware, d_expFo, d_arr, d_slew, a0, s0);
        readLitSmooth(d_f1[v], nPIs, piAlpha, tauFo, fDrive, wLow, piPhaseAware, d_expFo, d_arr, d_slew, a1, s1);
        float wa0, wa1, ws0, ws1;
        float aIn = lse2W(a0, a1, gamma, wa0, wa1);
        float sIn = lse2W(s0, s1, gammaS, ws0, ws1);
        d_fwdW[v * 2 + 0] = wa0;
        d_fwdW[v * 2 + 1] = ws0;
        d_slewIn[v] = sIn;
        d_arr[v] = aIn + 1.0f + alpha * ldV * (1.0f + beta * sIn);
        d_slew[v] = ldV;
        return;
    }

    int K = d_candCount[m];
    int base = m * maxK;
    float aMix = 0.0f, sMix = 0.0f;

    for (int k = 0; k < K; ++k) {
        int slot = base + k;
        float pk = d_prob[slot];
        int wLit = d_candWireLit[slot];
        float aK, sOutK, sInRoot = 0.0f;

        if (wLit >= 0) {
            readLitSmooth(wLit, nPIs, piAlpha, tauFo, fDrive, wLow, piPhaseAware, d_expFo, d_arr, d_slew, aK, sOutK);
        } else {
            int nG = d_candNumGates[slot];
            float gaArr[kGradMaxSubGates];
            float gaSlew[kGradMaxSubGates];
            int gBase = slot * kGradMaxSubGates;
            for (int g = 0; g < nG; ++g) {
                SubGate sg = d_candSubGates[gBase + g];
                float a0, s0, a1, s1;
                if (sg.src0 >= 0) {
                    readLitSmooth(sg.src0, nPIs, piAlpha, tauFo, fDrive, wLow, piPhaseAware, d_expFo, d_arr, d_slew, a0, s0);
                } else {
                    int p = -1 - sg.src0;
                    a0 = gaArr[p];
                    s0 = gaSlew[p];
                }
                if (sg.src1 >= 0) {
                    readLitSmooth(sg.src1, nPIs, piAlpha, tauFo, fDrive, wLow, piPhaseAware, d_expFo, d_arr, d_slew, a1, s1);
                } else {
                    int p = -1 - sg.src1;
                    a1 = gaArr[p];
                    s1 = gaSlew[p];
                }
                float wa0, wa1, ws0, ws1;
                float aIn = lse2W(a0, a1, gamma, wa0, wa1);
                float sIn = lse2W(s0, s1, gammaS, ws0, ws1);
                d_candFwdW[(gBase + g) * 2 + 0] = wa0;
                d_candFwdW[(gBase + g) * 2 + 1] = ws0;
                float ldG = (g == nG - 1) ? ldV : sg.load;
                gaArr[g] = aIn + 1.0f + alpha * ldG * (1.0f + beta * sIn);
                gaSlew[g] = ldG;
                if (g == nG - 1) sInRoot = sIn;
            }
            aK = gaArr[nG - 1];
            sOutK = ldV;
        }
        d_candArr[slot] = aK;
        d_candOutSlew[slot] = sOutK;
        d_candRootInSlew[slot] = sInRoot;
        aMix += pk * aK;
        sMix += pk * sOutK;
    }
    d_arr[v] = aMix;
    d_slew[v] = sMix;
    d_slewIn[v] = 0.0f;
}

// Hard-max discrete forward kernel for multi-threshold discrete line search
__global__ void k_fwd_level_hard(
    int startId, int count, int nPIs, int maxK,
    float alpha, float piAlpha, float beta, float fDrive, float wLow, bool piPhaseAware,
    const int * d_f0, const int * d_f1, const int * d_isRegionRoot,
    const int * d_discChoice, const int * d_candWireLit, const int * d_candNumGates,
    const SubGate * d_candSubGates, const float * d_expFo,
    float * d_arr, float * d_slew) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    int v = startId + idx;
    int m = d_isRegionRoot[v];
    float ldV = dualSlopeLoadHardF(d_expFo[v], fDrive, wLow);

    if (m < 0) {
        float a0, s0, a1, s1;
        readLitHard(d_f0[v], nPIs, piAlpha, fDrive, wLow, piPhaseAware, d_expFo, d_arr, d_slew, a0, s0);
        readLitHard(d_f1[v], nPIs, piAlpha, fDrive, wLow, piPhaseAware, d_expFo, d_arr, d_slew, a1, s1);
        float aIn = a0 >= a1 ? a0 : a1;
        float sIn = s0 >= s1 ? s0 : s1;
        d_arr[v] = aIn + 1.0f + alpha * ldV * (1.0f + beta * sIn);
        d_slew[v] = ldV;
        return;
    }

    int k = d_discChoice[m];
    int slot = m * maxK + k;
    int wLit = d_candWireLit[slot];
    if (wLit >= 0) {
        float aK, sK;
        readLitHard(wLit, nPIs, piAlpha, fDrive, wLow, piPhaseAware, d_expFo, d_arr, d_slew, aK, sK);
        d_arr[v] = aK;
        d_slew[v] = sK;
        return;
    }

    int nG = d_candNumGates[slot];
    float gaArr[kGradMaxSubGates];
    float gaSlew[kGradMaxSubGates];
    int gBase = slot * kGradMaxSubGates;
    for (int g = 0; g < nG; ++g) {
        SubGate sg = d_candSubGates[gBase + g];
        float a0, s0, a1, s1;
        if (sg.src0 >= 0) {
            readLitHard(sg.src0, nPIs, piAlpha, fDrive, wLow, piPhaseAware, d_expFo, d_arr, d_slew, a0, s0);
        } else {
            int p = -1 - sg.src0;
            a0 = gaArr[p];
            s0 = gaSlew[p];
        }
        if (sg.src1 >= 0) {
            readLitHard(sg.src1, nPIs, piAlpha, fDrive, wLow, piPhaseAware, d_expFo, d_arr, d_slew, a1, s1);
        } else {
            int p = -1 - sg.src1;
            a1 = gaArr[p];
            s1 = gaSlew[p];
        }
        float aIn = a0 >= a1 ? a0 : a1;
        float sIn = s0 >= s1 ? s0 : s1;
        float ldG = (g == nG - 1) ? ldV : sg.load;
        gaArr[g] = aIn + 1.0f + alpha * ldG * (1.0f + beta * sIn);
        gaSlew[g] = ldG;
    }
    d_arr[v] = gaArr[nG - 1];
    d_slew[v] = ldV;
}

// ---------------- Kernel 3: Loss Reduction (double) & PO Adjoints ----------------

__global__ void k_extract_po_arr(
    int nPOs, int nPIs, float piAlpha, float tauFo, float fDrive, float wLow, bool piPhaseAware, bool hardMode,
    const int * d_outs, const float * d_expFo, const float * d_arr, const float * d_slew,
    float * d_poArr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nPOs) return;
    float a, s;
    if (hardMode) {
        readLitHard(d_outs[i], nPIs, piAlpha, fDrive, wLow, piPhaseAware, d_expFo, d_arr, d_slew, a, s);
    } else {
        readLitSmooth(d_outs[i], nPIs, piAlpha, tauFo, fDrive, wLow, piPhaseAware, d_expFo, d_arr, d_slew, a, s);
    }
    d_poArr[i] = a;
}

__global__ void k_po_loss_stats(
    int nPOs, float poMax, float gammaPo, float tTarget,
    const float * d_poArr, double * d_wnsSumExp, double * d_tnsSum) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nPOs) return;
    float a = d_poArr[i];
    double e = exp(static_cast<double>(a - poMax) / static_cast<double>(gammaPo));
    atomicAdd(d_wnsSumExp, e);
    double sp = static_cast<double>(softplusF(a - tTarget, gammaPo));
    atomicAdd(d_tnsSum, sp);
}

__global__ void k_po_grad_init(
    int nPOs, int nPIs, bool piPhaseAware,
    float poMax, float gammaPo, float tTarget, float t1, float t2, float depth0, float poNorm,
    double wnsSumExp, const int * d_outs, const float * d_poArr,
    float * d_gArr, float * d_gSlew, float * d_gPiNegArr, float * d_gPiNegSlew) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nPOs) return;
    float a = d_poArr[i];
    float wWns = static_cast<float>(exp(static_cast<double>(a - poMax) / static_cast<double>(gammaPo)) / wnsSumExp);
    float dWns = (t2 / depth0) * wWns;
    float dTns = (t1 / (depth0 * poNorm)) * sigmoidF(a - tTarget, gammaPo);
    addLitGrad(d_outs[i], nPIs, piPhaseAware, dWns + dTns, 0.0f, d_gArr, d_gSlew, d_gPiNegArr, d_gPiNegSlew);
}

__global__ void k_aux_loss_terms(
    int M, int maxK, int nObjs, int nNodes, float lamArea, float lamFo, float fTh, float tauFo, float discLam,
    const int * d_candCount, const float * d_candDeltaArea, const int * d_foBase,
    const float * d_prob, const float * d_expFo,
    double * d_areaLoss, double * d_foLoss, double * d_discLoss) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    double invV0 = 1.0 / static_cast<double>(nNodes > 0 ? nNodes : 1);
    if (tid < M) {
        int K = d_candCount[tid];
        int base = tid * maxK;
        double ea = 0.0, sumP2 = 0.0;
        for (int k = 0; k < K; ++k) {
            double pk = static_cast<double>(d_prob[base + k]);
            ea += pk * static_cast<double>(d_candDeltaArea[base + k]);
            sumP2 += pk * pk;
        }
        atomicAdd(d_areaLoss, static_cast<double>(lamArea) * ea * invV0);
        atomicAdd(d_discLoss, static_cast<double>(discLam) * (1.0 - sumP2) * invV0);
    }
    if (lamFo > 0.0f && tid > 0 && tid < nObjs) {
        float bU = fmaxf(static_cast<float>(d_foBase[tid]), fTh);
        float sp = softplusF(d_expFo[tid] - bU, tauFo);
        if (sp > 0.0f) {
            atomicAdd(d_foLoss, static_cast<double>(lamFo) * static_cast<double>(sp) * invV0);
        }
    }
}

// ---------------- Kernel 4: Reverse-Level Arrival & Slew Backprop (Path 1) ----------------

__global__ void k_bwd_level(
    int startId, int count, int nPIs, int maxK,
    float alpha, float beta, float tauFo, float fDrive, float wLow, bool piPhaseAware,
    const int * d_f0, const int * d_f1, const int * d_isRegionRoot,
    const int * d_candCount, const int * d_candWireLit, const int * d_candNumGates,
    const SubGate * d_candSubGates, const float * d_prob, const float * d_expFo,
    const float * d_fwdW, const float * d_candFwdW,
    float * d_gArr, float * d_gSlew, float * d_gPiNegArr, float * d_gPiNegSlew) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    int v = startId + idx;
    float gA = d_gArr[v];
    float gS = d_gSlew[v];
    if (gA == 0.0f && gS == 0.0f) return;

    int m = d_isRegionRoot[v];
    float ldV = dualSlopeLoadSmoothF(d_expFo[v], tauFo, fDrive, wLow);

    if (m < 0) {
        if (gA == 0.0f) return; // ordinary gate output slew depends only on expFo[v], not on fanin slews
        float wa0 = d_fwdW[v * 2 + 0];
        float ws0 = d_fwdW[v * 2 + 1];
        float wa1 = 1.0f - wa0;
        float ws1 = 1.0f - ws0;
        float cSlew = gA * alpha * beta * ldV;
        addLitGrad(d_f0[v], nPIs, piPhaseAware, gA * wa0, cSlew * ws0, d_gArr, d_gSlew, d_gPiNegArr, d_gPiNegSlew);
        addLitGrad(d_f1[v], nPIs, piPhaseAware, gA * wa1, cSlew * ws1, d_gArr, d_gSlew, d_gPiNegArr, d_gPiNegSlew);
        return;
    }

    int K = d_candCount[m];
    int base = m * maxK;
    for (int k = 0; k < K; ++k) {
        int slot = base + k;
        float pk = d_prob[slot];
        if (pk == 0.0f) continue;
        int wLit = d_candWireLit[slot];
        if (wLit >= 0) {
            addLitGrad(wLit, nPIs, piPhaseAware, gA * pk, gS * pk, d_gArr, d_gSlew, d_gPiNegArr, d_gPiNegSlew);
            continue;
        }
        if (gA == 0.0f) continue;
        int nG = d_candNumGates[slot];
        float da[kGradMaxSubGates];
        for (int g = 0; g < nG; ++g) da[g] = 0.0f;
        da[nG - 1] = gA * pk;

        int gBase = slot * kGradMaxSubGates;
        for (int g = nG - 1; g >= 0; --g) {
            float dAg = da[g];
            if (dAg == 0.0f) continue;
            SubGate sg = d_candSubGates[gBase + g];
            float wa0 = d_candFwdW[(gBase + g) * 2 + 0];
            float ws0 = d_candFwdW[(gBase + g) * 2 + 1];
            float wa1 = 1.0f - wa0;
            float ws1 = 1.0f - ws0;
            float ldG = (g == nG - 1) ? ldV : sg.load;
            float dS_in = dAg * alpha * beta * ldG;

            if (sg.src0 >= 0) {
                addLitGrad(sg.src0, nPIs, piPhaseAware, dAg * wa0, dS_in * ws0, d_gArr, d_gSlew, d_gPiNegArr, d_gPiNegSlew);
            } else {
                da[-1 - sg.src0] += dAg * wa0;
            }
            if (sg.src1 >= 0) {
                addLitGrad(sg.src1, nPIs, piPhaseAware, dAg * wa1, dS_in * ws1, d_gArr, d_gSlew, d_gPiNegArr, d_gPiNegSlew);
            } else {
                da[-1 - sg.src1] += dAg * wa1;
            }
        }
    }
}

// ---------------- Kernel 5: Exact Fanout Gradient Across All 3 Node Types (Path 2) ----------------

__global__ void k_fanout_grad(
    int nPIs, int nObjs, int nNodes, int maxK,
    float alpha, float piAlpha, float beta, float lamFo, float fTh, float tauFo,
    float fDrive, float wLow,
    const int * d_isRegionRoot, const int * d_candCount, const int * d_candWireLit, const int * d_foBase,
    const float * d_prob, const float * d_expFo, const float * d_slewIn, const float * d_candRootInSlew,
    const float * d_gArr, const float * d_gSlew, const float * d_gPiNegArr, const float * d_gPiNegSlew,
    float * d_gFo) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u <= 0 || u >= nObjs) {
        if (u == 0) d_gFo[0] = 0.0f;
        return;
    }
    float ef = d_expFo[u];
    float sig = dualSlopeLoadDerivF(ef, tauFo, fDrive, wLow);
    float rEx = 0.0f;
    if (lamFo > 0.0f) {
        float bU = fmaxf(static_cast<float>(d_foBase[u]), fTh);
        rEx = (lamFo / static_cast<float>(nNodes > 0 ? nNodes : 1)) * sigmoidF(ef - bU, tauFo);
    }

    if (u <= nPIs) {
        d_gFo[u] = sig * (d_gPiNegArr[u] * piAlpha + d_gPiNegSlew[u]) + rEx;
        return;
    }

    int m = d_isRegionRoot[u];
    if (m < 0) {
        d_gFo[u] = sig * (d_gArr[u] * alpha * (1.0f + beta * d_slewIn[u]) + d_gSlew[u]) + rEx;
        return;
    }

    int K = d_candCount[m];
    int base = m * maxK;
    float gA = d_gArr[u], gS = d_gSlew[u];
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        int slot = base + k;
        if (d_candWireLit[slot] >= 0) continue; // wire-fold does not use load(r_m)
        float pk = d_prob[slot];
        acc += pk * (gA * alpha * (1.0f + beta * d_candRootInSlew[slot]) + gS);
    }
    d_gFo[u] = sig * acc + rEx;
}

// ---------------- Kernel 6: Region Gradient Assembly, Softmax Jacobian & Clipped Adam ----------------

__global__ void k_region_grad_and_adam(
    int M, int nNodes, int maxK, float tauP, float lamArea, float discLam,
    float lr, float stepClip, int stepIdx, bool doUpdate,
    const int * d_regionRoot, const int * d_candCount, const float * d_candDeltaArea,
    const int * d_foDeltaOffset, const int * d_foDeltaNode, const int * d_foDeltaVal,
    const float * d_prob, const float * d_candArr, const float * d_candOutSlew,
    const float * d_gArr, const float * d_gSlew, const float * d_gFo,
    float * d_logits, float * d_adamM, float * d_adamV, float * d_gLogitsOut) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;

    int K = d_candCount[m];
    int base = m * maxK;
    int r = d_regionRoot[m];
    float gAr = d_gArr[r];
    float gSr = d_gSlew[r];
    double invV0 = 1.0 / static_cast<double>(nNodes > 0 ? nNodes : 1);

    double gp[kGradMaxK];
    double dotPG = 0.0;
    for (int k = 0; k < K; ++k) {
        int slot = base + k;
        double pk = static_cast<double>(d_prob[slot]);
        double g1 = static_cast<double>(gAr) * static_cast<double>(d_candArr[slot]) +
                    static_cast<double>(gSr) * static_cast<double>(d_candOutSlew[slot]);
        double g2 = 0.0;
        if (k > 0) {
            int st = d_foDeltaOffset[slot];
            int ed = d_foDeltaOffset[slot + 1];
            for (int e = st; e < ed; ++e) {
                g2 += static_cast<double>(d_gFo[d_foDeltaNode[e]]) * static_cast<double>(d_foDeltaVal[e]);
            }
        }
        double g3 = static_cast<double>(lamArea) * static_cast<double>(d_candDeltaArea[slot]) * invV0;
        double g4 = -2.0 * static_cast<double>(discLam) * pk * invV0;
        gp[k] = g1 + g2 + g3 + g4;
        dotPG += pk * gp[k];
    }

    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float b1Corr = 1.0f - powf(b1, static_cast<float>(stepIdx));
    float b2Corr = 1.0f - powf(b2, static_cast<float>(stepIdx));

    for (int k = 0; k < K; ++k) {
        int slot = base + k;
        float gz = static_cast<float>((static_cast<double>(d_prob[slot]) / static_cast<double>(tauP)) * (gp[k] - dotPG));
        if (d_gLogitsOut) d_gLogitsOut[slot] = gz;
        if (doUpdate) {
            float mNew = b1 * d_adamM[slot] + (1.0f - b1) * gz;
            float vNew = b2 * d_adamV[slot] + (1.0f - b2) * gz * gz;
            d_adamM[slot] = mNew;
            d_adamV[slot] = vNew;
            float mHat = mNew / b1Corr;
            float vHat = vNew / b2Corr;
            float dz = lr * mHat / (sqrtf(vHat) + eps);
            if (dz > stepClip) dz = stepClip;
            if (dz < -stepClip) dz = -stepClip;
            d_logits[slot] -= dz;
        }
    }
    for (int k = K; k < maxK; ++k) {
        if (d_gLogitsOut) d_gLogitsOut[base + k] = 0.0f;
    }
}

__global__ void k_preset_choice_and_exp_fo(
    int M, int maxK, const int * d_discChoice, const int * d_candDeltaAnd,
    const int * d_foDeltaOffset, const int * d_foDeltaNode, const int * d_foDeltaVal,
    float * d_expFo, int * d_totalDeltaAnd) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    int bestK = d_discChoice[m];
    if (bestK > 0) {
        int slot = m * maxK + bestK;
        atomicAdd(d_totalDeltaAnd, d_candDeltaAnd[slot]);
        int beg = d_foDeltaOffset[slot];
        int end = d_foDeltaOffset[slot + 1];
        for (int idx = beg; idx < end; ++idx) {
            atomicAdd(&d_expFo[d_foDeltaNode[idx]], static_cast<float>(d_foDeltaVal[idx]));
        }
    }
}

// ---------------- Host Orchestrator ----------------

GradSolveStats solveJointGradGPU(const GradProblem & prob, const Rw4BParams & params,
                                 const DiscGuardFn & guardFn) {
    GradSolveStats stats;
    if (prob.M <= 0 || prob.nNodes <= 0 || prob.nPOs <= 0) return stats;

    auto tLoop0 = std::chrono::steady_clock::now();

    const int nPIs = prob.nPIs;
    const int nPOs = prob.nPOs;
    const int nObjs = prob.nObjs;
    const int nNodes = prob.nNodes;
    const int maxLv = prob.maxLv;
    const int M = prob.M;
    const int maxK = prob.maxK;
    const int MK = M * maxK;
    const int nnz = static_cast<int>(prob.foDeltaNode.size());
    const auto & lvOff = *prob.lvOff;
    auto tAlloc0 = std::chrono::steady_clock::now();

    // Allocate device arrays once per outer round
    int *d_f0 = nullptr, *d_f1 = nullptr, *d_outs = nullptr, *d_foBase = nullptr;
    int *d_regionRoot = nullptr, *d_isRegionRoot = nullptr, *d_candCount = nullptr;
    int *d_candDeltaAnd = nullptr, *d_candWireLit = nullptr, *d_candNumGates = nullptr;
    int *d_foDeltaOffset = nullptr, *d_foDeltaNode = nullptr, *d_foDeltaVal = nullptr;
    int *d_discChoice = nullptr, *d_totalDeltaAnd = nullptr;
    SubGate * d_candSubGates = nullptr;
    float *d_candDeltaArea = nullptr;
    float *d_logits = nullptr, *d_prob = nullptr, *d_adamM = nullptr, *d_adamV = nullptr, *d_gLogits = nullptr;
    float *d_expFo = nullptr, *d_arr = nullptr, *d_slew = nullptr, *d_slewIn = nullptr, *d_fwdW = nullptr;
    float *d_candArr = nullptr, *d_candOutSlew = nullptr, *d_candRootInSlew = nullptr, *d_candFwdW = nullptr;
    float *d_gArr = nullptr, *d_gSlew = nullptr, *d_gPiNegArr = nullptr, *d_gPiNegSlew = nullptr, *d_gFo = nullptr;
    float *d_poArr = nullptr;
    double *d_lossBuf = nullptr; // [5]: wnsSumExp, tnsSum, areaLoss, foLoss, discLoss

    CHECK_CUDA(cudaMalloc(&d_f0, nObjs * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_f1, nObjs * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_outs, nPOs * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_foBase, nObjs * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_regionRoot, M * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_isRegionRoot, nObjs * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_candCount, M * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_candDeltaAnd, MK * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_candWireLit, MK * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_candNumGates, MK * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_candSubGates, static_cast<size_t>(MK) * kGradMaxSubGates * sizeof(SubGate)));
    CHECK_CUDA(cudaMalloc(&d_foDeltaOffset, (MK + 1) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_foDeltaNode, std::max(1, nnz) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_foDeltaVal, std::max(1, nnz) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_discChoice, M * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_totalDeltaAnd, sizeof(int)));

    CHECK_CUDA(cudaMalloc(&d_candDeltaArea, MK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_logits, MK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_prob, MK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_adamM, MK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_adamV, MK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gLogits, MK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_expFo, nObjs * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_arr, nObjs * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_slew, nObjs * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_slewIn, nObjs * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_fwdW, static_cast<size_t>(nObjs) * 2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_candArr, MK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_candOutSlew, MK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_candRootInSlew, MK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_candFwdW, static_cast<size_t>(MK) * kGradMaxSubGates * 2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gArr, nObjs * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gSlew, nObjs * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gPiNegArr, (nPIs + 1) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gPiNegSlew, (nPIs + 1) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gFo, nObjs * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_poArr, nPOs * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_lossBuf, 5 * sizeof(double)));
    auto tAlloc1 = std::chrono::steady_clock::now();
    stats.msAlloc = std::chrono::duration<double, std::milli>(tAlloc1 - tAlloc0).count();
    {
        size_t bytes =
            static_cast<size_t>(nObjs) * (4 * sizeof(int) + 9 * sizeof(float)) +
            static_cast<size_t>(nPOs) * (sizeof(int) + sizeof(float)) +
            static_cast<size_t>(nPIs + 1) * (2 * sizeof(float)) +
            static_cast<size_t>(M) * (3 * sizeof(int)) +
            static_cast<size_t>(MK) * (4 * sizeof(int) + 9 * sizeof(float) +
                                       kGradMaxSubGates * (sizeof(SubGate) + 2 * sizeof(float))) +
            static_cast<size_t>(std::max(1, nnz)) * (2 * sizeof(int)) +
            5 * sizeof(double);
        stats.gpuMemMB = static_cast<double>(bytes) / (1024.0 * 1024.0);
    }

    // Upload static problem buffers
    auto tH2D0 = std::chrono::steady_clock::now();
    CHECK_CUDA(cudaMemcpy(d_f0, prob.f0->data(), nObjs * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_f1, prob.f1->data(), nObjs * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_outs, prob.outs->data(), nPOs * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_foBase, prob.foBase.data(), nObjs * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_regionRoot, prob.regionRoot.data(), M * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_isRegionRoot, prob.isRegionRoot.data(), nObjs * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_candCount, prob.candCount.data(), M * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_candDeltaAnd, prob.candDeltaAnd.data(), MK * sizeof(int), cudaMemcpyHostToDevice));
    std::vector<float> hCandDeltaArea(MK, 0.0f);
    if (static_cast<int>(prob.candDeltaArea.size()) == MK) {
        hCandDeltaArea = prob.candDeltaArea;
    } else {
        for (int i = 0; i < MK; ++i) hCandDeltaArea[i] = static_cast<float>(prob.candDeltaAnd[i]);
    }
    CHECK_CUDA(cudaMemcpy(d_candDeltaArea, hCandDeltaArea.data(), MK * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_candWireLit, prob.candWireLit.data(), MK * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_candNumGates, prob.candNumGates.data(), MK * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_candSubGates, prob.candSubGates.data(),
                          static_cast<size_t>(MK) * kGradMaxSubGates * sizeof(SubGate), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_foDeltaOffset, prob.foDeltaOffset.data(), (MK + 1) * sizeof(int), cudaMemcpyHostToDevice));
    if (nnz > 0) {
        CHECK_CUDA(cudaMemcpy(d_foDeltaNode, prob.foDeltaNode.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_foDeltaVal, prob.foDeltaVal.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
    }

    // Warm-start logits at configurable z0 (default 2.5)
    const float z0Val = params.gradZ0;
    auto initWarmLogits = [&](std::vector<float> & zVec) {
        std::fill(zVec.begin(), zVec.end(), 0.0f);
        for (int m = 0; m < M; ++m) {
            zVec[m * maxK + 0] = z0Val;
        }
    };
    std::vector<float> hLogits(MK, 0.0f);
    initWarmLogits(hLogits);
    CHECK_CUDA(cudaMemcpy(d_logits, hLogits.data(), MK * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_adamM, 0, MK * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_adamV, 0, MK * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_arr, 0, (nPIs + 1) * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_slew, 0, (nPIs + 1) * sizeof(float)));
    auto tH2D1 = std::chrono::steady_clock::now();
    stats.msH2D = std::chrono::duration<double, std::milli>(tH2D1 - tH2D0).count();

    const float alpha = params.fanoutAlpha;
    const float piAlpha = params.piFanoutAlpha;
    const float beta = params.slewBeta;
    const bool piPhaseAware = params.piPhaseAware;
    const float depth0 = std::max(prob.depth0, 1.0f);
    const float tau0 = std::max(prob.tau0, 1.0f);
    const float tTarget = params.tnsRho * depth0;
    const float lamArea = params.gradLamArea;
    const float lamFo = params.foIncLam;
    const float fTh = params.foIncTh;
    const float tauFo = params.gradTauFo;
    const float fDrive = params.foDriveKnee;
    const float wLow = params.foLowWeight;
    const float stepClip = params.gradStepClip;
    const float tauPFinal = params.gradTauPFinal;
    const bool useSgd = (params.gradOptim == "sgd");
    if (params.verbose >= 1) {
        printf("rw4b-grad cfg: optim=%s lr=%.3f steps=%d lamArea=%.3f z0=%.2f tauPFinal=%.2f stepClip=%.2f tauFo=%.2f discLam=%.2f foIncLam=%.2f foKnee=%.2f foWLow=%.2f techAreaCal=%d etaCut=%.2f\n",
               params.gradOptim.c_str(), params.gradLr, params.gradSteps, lamArea, z0Val,
               tauPFinal, stepClip, tauFo, params.discLam, lamFo, fDrive, wLow,
               params.techAreaCal ? 1 : 0, params.etaCut);
    }

    std::vector<float> hPoArr(nPOs, 0.0f);
    float poNorm = 1.0f;

    // Reusable host buffers for --deterministic mode (zero floating-point atomicAdd non-determinism)
    std::vector<float> hProbDet, hExpFoDet, hFwdWDet, hCandFwdWDet;
    std::vector<float> hGArrDet, hGSlewDet, hGPiNegArrDet, hGPiNegSlewDet;
    if (params.deterministic) {
        hProbDet.resize(MK, 0.0f);
        hExpFoDet.resize(nObjs, 0.0f);
        hFwdWDet.resize(static_cast<size_t>(nObjs) * 2, 0.0f);
        hCandFwdWDet.resize(static_cast<size_t>(MK) * kGradMaxSubGates * 2, 0.0f);
        hGArrDet.resize(nObjs, 0.0f);
        hGSlewDet.resize(nObjs, 0.0f);
        hGPiNegArrDet.resize(nPIs + 1, 0.0f);
        hGPiNegSlewDet.resize(nPIs + 1, 0.0f);
    }

    auto hSoftplusF = [](float x, float tau) -> float {
        float z = x / tau;
        if (z > 20.0f) return x;
        if (z < -20.0f) return 0.0f;
        return tau * log1pf(expf(z));
    };
    auto hSigmoidF = [](float x, float tau) -> float {
        float z = x / tau;
        if (z > 20.0f) return 1.0f;
        if (z < -20.0f) return 0.0f;
        return 1.0f / (1.0f + expf(-z));
    };

    // Helper: run forward + loss (and optionally backward + Adam update)
    auto runStep = [&](float tauP, float gamma, float gammaS, float gammaPo,
                       float t1, float t2, float discLam, bool doBackward, bool doUpdate,
                       int stepIdx, bool computePoNorm, int traceStep = -1) -> double {
        if (params.deterministic) {
            CHECK_CUDA(cudaMemcpy(hLogits.data(), d_logits, MK * sizeof(float), cudaMemcpyDeviceToHost));
            for (int u = 0; u < nObjs; ++u) hExpFoDet[u] = static_cast<float>(prob.foBase[u]);
            for (int m = 0; m < M; ++m) {
                int K = prob.candCount[m];
                int base = m * maxK;
                float mx = hLogits[base];
                for (int k = 1; k < K; ++k) mx = std::max(mx, hLogits[base + k]);
                float sumE = 0.0f;
                for (int k = 0; k < K; ++k) {
                    float e = expf((hLogits[base + k] - mx) / tauP);
                    hProbDet[base + k] = e;
                    sumE += e;
                }
                float invS = 1.0f / sumE;
                for (int k = 0; k < K; ++k) {
                    float pk = hProbDet[base + k] * invS;
                    hProbDet[base + k] = pk;
                    if (k > 0 && pk > 0.0f) {
                        int beg = prob.foDeltaOffset[base + k];
                        int end = prob.foDeltaOffset[base + k + 1];
                        for (int idx = beg; idx < end; ++idx) {
                            hExpFoDet[prob.foDeltaNode[idx]] += pk * static_cast<float>(prob.foDeltaVal[idx]);
                        }
                    }
                }
                for (int k = K; k < maxK; ++k) hProbDet[base + k] = 0.0f;
            }
            CHECK_CUDA(cudaMemcpy(d_prob, hProbDet.data(), MK * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_expFo, hExpFoDet.data(), nObjs * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            k_init_exp_fo<<<(nObjs + kGradBlock - 1) / kGradBlock, kGradBlock>>>(nObjs, d_foBase, d_expFo);
            k_softmax_and_exp_fo<<<(M + kGradBlock - 1) / kGradBlock, kGradBlock>>>(
                M, maxK, tauP, d_candCount, d_logits, d_foDeltaOffset, d_foDeltaNode, d_foDeltaVal, d_prob, d_expFo);
        }

        for (int l = 1; l <= maxLv; ++l) {
            int cnt = lvOff[l + 1] - lvOff[l];
            if (cnt <= 0) continue;
            k_fwd_level<<<(cnt + kGradBlock - 1) / kGradBlock, kGradBlock>>>(
                lvOff[l], cnt, nPIs, maxK, alpha, piAlpha, beta, gamma, gammaS, tauFo, fDrive, wLow, piPhaseAware,
                d_f0, d_f1, d_isRegionRoot, d_candCount, d_candWireLit, d_candNumGates,
                d_candSubGates, d_prob, d_expFo, d_arr, d_slew, d_slewIn, d_fwdW,
                d_candArr, d_candOutSlew, d_candRootInSlew, d_candFwdW);
        }

        k_extract_po_arr<<<(nPOs + kGradBlock - 1) / kGradBlock, kGradBlock>>>(
            nPOs, nPIs, piAlpha, tauFo, fDrive, wLow, piPhaseAware, false, d_outs, d_expFo, d_arr, d_slew, d_poArr);
        CHECK_CUDA(cudaMemcpy(hPoArr.data(), d_poArr, nPOs * sizeof(float), cudaMemcpyDeviceToHost));
        float poMax = hPoArr[0];
        for (int i = 1; i < nPOs; ++i)
            if (hPoArr[i] > poMax) poMax = hPoArr[i];

        if (computePoNorm) {
            int cntNear = 0;
            for (int i = 0; i < nPOs; ++i)
                if (hPoArr[i] >= tTarget - gammaPo) cntNear++;
            poNorm = static_cast<float>(std::max(1, cntNear));
        }

        double hLoss[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        if (params.deterministic) {
            for (int i = 0; i < nPOs; ++i) {
                double a = static_cast<double>(hPoArr[i]);
                hLoss[0] += std::exp((a - static_cast<double>(poMax)) / static_cast<double>(gammaPo));
                double z = (a - static_cast<double>(tTarget)) / static_cast<double>(gammaPo);
                double sp = (z > 30.0) ? (a - static_cast<double>(tTarget))
                                       : ((z < -30.0) ? 0.0 : static_cast<double>(gammaPo) * std::log1p(std::exp(z)));
                hLoss[1] += sp;
            }
            double invV0 = 1.0 / static_cast<double>(nNodes > 0 ? nNodes : 1);
            for (int m = 0; m < M; ++m) {
                int K = prob.candCount[m];
                int base = m * maxK;
                double ea = 0.0, sumP2 = 0.0;
                for (int k = 0; k < K; ++k) {
                    double pk = static_cast<double>(hProbDet[base + k]);
                    ea += pk * static_cast<double>(hCandDeltaArea[base + k]);
                    sumP2 += pk * pk;
                }
                hLoss[2] += static_cast<double>(lamArea) * ea * invV0;
                hLoss[4] += static_cast<double>(discLam) * (1.0 - sumP2) * invV0;
            }
            if (lamFo > 0.0f) {
                for (int u = 1; u < nObjs; ++u) {
                    float bU = std::max(static_cast<float>(prob.foBase[u]), fTh);
                    float sp = hSoftplusF(hExpFoDet[u] - bU, tauFo);
                    hLoss[3] += static_cast<double>(lamFo) * static_cast<double>(sp) * invV0;
                }
            }
        } else {
            CHECK_CUDA(cudaMemset(d_lossBuf, 0, 5 * sizeof(double)));
            k_po_loss_stats<<<(nPOs + kGradBlock - 1) / kGradBlock, kGradBlock>>>(
                nPOs, poMax, gammaPo, tTarget, d_poArr, d_lossBuf + 0, d_lossBuf + 1);
            int maxAux = std::max(M, nObjs);
            k_aux_loss_terms<<<(maxAux + kGradBlock - 1) / kGradBlock, kGradBlock>>>(
                M, maxK, nObjs, nNodes, lamArea, lamFo, fTh, tauFo, discLam,
                d_candCount, d_candDeltaArea, d_foBase, d_prob, d_expFo,
                d_lossBuf + 2, d_lossBuf + 3, d_lossBuf + 4);
            CHECK_CUDA(cudaMemcpy(hLoss, d_lossBuf, 5 * sizeof(double), cudaMemcpyDeviceToHost));
        }
        double wnsSumExp = hLoss[0];
        double wns = static_cast<double>(poMax) + static_cast<double>(gammaPo) * std::log(std::max(wnsSumExp, 1e-30));
        double tns = hLoss[1] / static_cast<double>(poNorm);
        double totalLoss = static_cast<double>(t1) * (tns / static_cast<double>(depth0)) +
                           static_cast<double>(t2) * (wns / static_cast<double>(depth0)) +
                           hLoss[2] + hLoss[3] + hLoss[4];

        if (traceStep >= 0) {
            printf("rw4b-grad trace step=%d loss=%.9g softD=%.9g nearPO=%.9g area=%.9g fanout=%.9g gini=%.9g poNorm=%.0f\n",
                   traceStep, totalLoss, wns, tns, hLoss[2], hLoss[3], hLoss[4], poNorm);
        }

        if (doBackward) {
            if (params.deterministic) {
                CHECK_CUDA(cudaMemcpy(hFwdWDet.data(), d_fwdW, static_cast<size_t>(nObjs) * 2 * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hCandFwdWDet.data(), d_candFwdW, static_cast<size_t>(MK) * kGradMaxSubGates * 2 * sizeof(float), cudaMemcpyDeviceToHost));
                std::fill(hGArrDet.begin(), hGArrDet.end(), 0.0f);
                std::fill(hGSlewDet.begin(), hGSlewDet.end(), 0.0f);
                std::fill(hGPiNegArrDet.begin(), hGPiNegArrDet.end(), 0.0f);
                std::fill(hGPiNegSlewDet.begin(), hGPiNegSlewDet.end(), 0.0f);
                auto hAddLitGrad = [&](int lit, float ga, float gs) {
                    int u = lit >> 1;
                    if (u <= 0) return;
                    if (u <= nPIs) {
                        if (piPhaseAware && (lit & 1)) {
                            hGPiNegArrDet[u] += ga;
                            hGPiNegSlewDet[u] += gs;
                        }
                        return;
                    }
                    hGArrDet[u] += ga;
                    hGSlewDet[u] += gs;
                };
                const auto & outsVec = *prob.outs;
                const auto & f0Vec = *prob.f0;
                const auto & f1Vec = *prob.f1;
                for (int i = 0; i < nPOs; ++i) {
                    float a = hPoArr[i];
                    double wWns = std::exp((static_cast<double>(a) - static_cast<double>(poMax)) / static_cast<double>(gammaPo))
                                  / std::max(wnsSumExp, 1e-30);
                    float wTns = hSigmoidF(a - tTarget, gammaPo) / poNorm;
                    float gPo = (t2 * static_cast<float>(wWns) + t1 * wTns) / depth0;
                    hAddLitGrad(outsVec[i], gPo, 0.0f);
                }
                for (int l = maxLv; l >= 1; --l) {
                    for (int v = lvOff[l]; v < lvOff[l + 1]; ++v) {
                        float gA = hGArrDet[v], gS = hGSlewDet[v];
                        if (gA == 0.0f && gS == 0.0f) continue;
                        int m = prob.isRegionRoot[v];
                        float ldV = wLow * hSoftplusF(hExpFoDet[v] - 1.0f, tauFo) +
                                    (1.0f - wLow) * hSoftplusF(hExpFoDet[v] - fDrive, tauFo);
                        if (m < 0) {
                            if (gA == 0.0f) continue;
                            float wa0 = hFwdWDet[v * 2 + 0], ws0 = hFwdWDet[v * 2 + 1];
                            float cSlew = gA * alpha * beta * ldV;
                            hAddLitGrad(f0Vec[v], gA * wa0, cSlew * ws0);
                            hAddLitGrad(f1Vec[v], gA * (1.0f - wa0), cSlew * (1.0f - ws0));
                            continue;
                        }
                        int K = prob.candCount[m];
                        int base = m * maxK;
                        for (int k = 0; k < K; ++k) {
                            int slot = base + k;
                            float pk = hProbDet[slot];
                            if (pk == 0.0f) continue;
                            int wLit = prob.candWireLit[slot];
                            if (wLit >= 0) {
                                hAddLitGrad(wLit, gA * pk, gS * pk);
                                continue;
                            }
                            if (gA == 0.0f) continue;
                            int nG = prob.candNumGates[slot];
                            float da[kGradMaxSubGates];
                            for (int g = 0; g < nG; ++g) da[g] = 0.0f;
                            da[nG - 1] = gA * pk;
                            int gBase = slot * kGradMaxSubGates;
                            for (int g = nG - 1; g >= 0; --g) {
                                float dAg = da[g];
                                if (dAg == 0.0f) continue;
                                SubGate sg = prob.candSubGates[gBase + g];
                                float wa0 = hCandFwdWDet[(gBase + g) * 2 + 0];
                                float ws0 = hCandFwdWDet[(gBase + g) * 2 + 1];
                                float ldG = (g == nG - 1) ? ldV : sg.load;
                                float dS_in = dAg * alpha * beta * ldG;
                                if (sg.src0 >= 0) hAddLitGrad(sg.src0, dAg * wa0, dS_in * ws0);
                                else da[-1 - sg.src0] += dAg * wa0;
                                if (sg.src1 >= 0) hAddLitGrad(sg.src1, dAg * (1.0f - wa0), dS_in * (1.0f - ws0));
                                else da[-1 - sg.src1] += dAg * (1.0f - wa0);
                            }
                        }
                    }
                }
                CHECK_CUDA(cudaMemcpy(d_gArr, hGArrDet.data(), nObjs * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_gSlew, hGSlewDet.data(), nObjs * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_gPiNegArr, hGPiNegArrDet.data(), (nPIs + 1) * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_gPiNegSlew, hGPiNegSlewDet.data(), (nPIs + 1) * sizeof(float), cudaMemcpyHostToDevice));
            } else {
                CHECK_CUDA(cudaMemset(d_gArr, 0, nObjs * sizeof(float)));
                CHECK_CUDA(cudaMemset(d_gSlew, 0, nObjs * sizeof(float)));
                CHECK_CUDA(cudaMemset(d_gPiNegArr, 0, (nPIs + 1) * sizeof(float)));
                CHECK_CUDA(cudaMemset(d_gPiNegSlew, 0, (nPIs + 1) * sizeof(float)));

                k_po_grad_init<<<(nPOs + kGradBlock - 1) / kGradBlock, kGradBlock>>>(
                    nPOs, nPIs, piPhaseAware, poMax, gammaPo, tTarget, t1, t2, depth0, poNorm,
                    wnsSumExp, d_outs, d_poArr, d_gArr, d_gSlew, d_gPiNegArr, d_gPiNegSlew);

                for (int l = maxLv; l >= 1; --l) {
                    int cnt = lvOff[l + 1] - lvOff[l];
                    if (cnt <= 0) continue;
                    k_bwd_level<<<(cnt + kGradBlock - 1) / kGradBlock, kGradBlock>>>(
                        lvOff[l], cnt, nPIs, maxK, alpha, beta, tauFo, fDrive, wLow, piPhaseAware,
                        d_f0, d_f1, d_isRegionRoot, d_candCount, d_candWireLit, d_candNumGates,
                        d_candSubGates, d_prob, d_expFo, d_fwdW, d_candFwdW,
                        d_gArr, d_gSlew, d_gPiNegArr, d_gPiNegSlew);
                }
            }

            if (params.noFoGrad) {
                CHECK_CUDA(cudaMemset(d_gFo, 0, nObjs * sizeof(float)));
            } else {
                k_fanout_grad<<<(nObjs + kGradBlock - 1) / kGradBlock, kGradBlock>>>(
                    nPIs, nObjs, nNodes, maxK, alpha, piAlpha, beta, lamFo, fTh, tauFo, fDrive, wLow,
                    d_isRegionRoot, d_candCount, d_candWireLit, d_foBase, d_prob, d_expFo, d_slewIn, d_candRootInSlew,
                    d_gArr, d_gSlew, d_gPiNegArr, d_gPiNegSlew, d_gFo);
            }

            if (useSgd && doUpdate) {
                k_region_grad_and_adam<<<(M + kGradBlock - 1) / kGradBlock, kGradBlock>>>(
                    M, nNodes, maxK, tauP, lamArea, discLam, params.gradLr, stepClip, stepIdx, false,
                    d_regionRoot, d_candCount, d_candDeltaArea, d_foDeltaOffset, d_foDeltaNode, d_foDeltaVal,
                    d_prob, d_candArr, d_candOutSlew, d_gArr, d_gSlew, d_gFo,
                    d_logits, d_adamM, d_adamV, d_gLogits);
                std::vector<float> hGradSgd(MK, 0.0f);
                CHECK_CUDA(cudaMemcpy(hGradSgd.data(), d_gLogits, MK * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hLogits.data(), d_logits, MK * sizeof(float), cudaMemcpyDeviceToHost));
                double sumSq = 0.0;
                int activeCnt = 0;
                for (int m = 0; m < M; ++m) {
                    int K = prob.candCount[m];
                    for (int k = 0; k < K; ++k) {
                        double g = static_cast<double>(hGradSgd[m * maxK + k]);
                        sumSq += g * g;
                        activeCnt++;
                    }
                }
                double rms = std::sqrt(sumSq / static_cast<double>(std::max(1, activeCnt)));
                double scale = static_cast<double>(params.gradLr) / (1e-6 + rms);
                for (int m = 0; m < M; ++m) {
                    int K = prob.candCount[m];
                    for (int k = 0; k < K; ++k) {
                        int slot = m * maxK + k;
                        float dz = static_cast<float>(scale * static_cast<double>(hGradSgd[slot]));
                        if (dz > stepClip) dz = stepClip;
                        if (dz < -stepClip) dz = -stepClip;
                        hLogits[slot] -= dz;
                    }
                }
                CHECK_CUDA(cudaMemcpy(d_logits, hLogits.data(), MK * sizeof(float), cudaMemcpyHostToDevice));
            } else {
                k_region_grad_and_adam<<<(M + kGradBlock - 1) / kGradBlock, kGradBlock>>>(
                    M, nNodes, maxK, tauP, lamArea, discLam, params.gradLr, stepClip, stepIdx, doUpdate,
                    d_regionRoot, d_candCount, d_candDeltaArea, d_foDeltaOffset, d_foDeltaNode, d_foDeltaVal,
                    d_prob, d_candArr, d_candOutSlew, d_gArr, d_gSlew, d_gFo,
                    d_logits, d_adamM, d_adamV, d_gLogits);
                if (params.cpuGpuParity && stepIdx == 1 && doUpdate) {
                    stats.step0Grad.resize(MK, 0.0f);
                    CHECK_CUDA(cudaMemcpy(stats.step0Grad.data(), d_gLogits, MK * sizeof(float), cudaMemcpyDeviceToHost));
                }
            }
        }
        return totalLoss;
    };

    // Initialize poNorm using initial state
    float wTotal = params.adpW;

    // Optional Stage B-1 Hard Gate: Exact Double-Precision Central Finite-Difference Check
    // Compares GPU float32 analytical backward gradients (hAnaGrad) against exact fp64 central FD (eps=1e-6).
    if (params.gradCheck) {
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < prob.candCount[m]; ++k) {
                hLogits[m * maxK + k] = 0.15f * static_cast<float>((m * 7 + k * 3) % 5 - 2);
            }
        }
        CHECK_CUDA(cudaMemcpy(d_logits, hLogits.data(), MK * sizeof(float), cudaMemcpyHostToDevice));
        float chkTauP = 0.8f, chkGamma = 1.0f * tau0, chkGammaS = 1.0f, chkDisc = 0.35f;
        float chkT1 = 0.6f * wTotal, chkT2 = 0.4f * wTotal;
        runStep(chkTauP, chkGamma, chkGammaS, chkGamma, chkT1, chkT2, chkDisc, true, false, 1, true);
        std::vector<float> hAnaGrad(MK, 0.0f);
        CHECK_CUDA(cudaMemcpy(hAnaGrad.data(), d_gLogits, MK * sizeof(float), cudaMemcpyDeviceToHost));

        // Double-precision host mirror of exact smooth forward + loss (used ONLY for --grad-check)
        auto softplusD = [](double x, double tau) -> double {
            double z = x / tau;
            if (z > 30.0) return x;
            if (z < -30.0) return 0.0;
            return tau * std::log1p(std::exp(z));
        };
        auto lse2D = [](double a, double b, double g) -> double {
            double mx = a >= b ? a : b;
            return mx + g * std::log(std::exp((a - mx) / g) + std::exp((b - mx) / g));
        };
        std::vector<double> zD(MK);
        for (int i = 0; i < MK; ++i) zD[i] = static_cast<double>(hLogits[i]);

        auto evalLossDouble = [&]() -> double {
            std::vector<double> pD(MK, 0.0), expFoD(nObjs, 0.0), arrD(nObjs, 0.0), slewD(nObjs, 0.0);
            for (int u = 0; u < nObjs; ++u) expFoD[u] = static_cast<double>(prob.foBase[u]);
            for (int m = 0; m < M; ++m) {
                int K = prob.candCount[m], base = m * maxK;
                double mx = zD[base];
                for (int k = 1; k < K; ++k) if (zD[base + k] > mx) mx = zD[base + k];
                double sE = 0.0;
                for (int k = 0; k < K; ++k) { pD[base + k] = std::exp((zD[base + k] - mx) / chkTauP); sE += pD[base + k]; }
                for (int k = 0; k < K; ++k) {
                    pD[base + k] /= sE;
                    if (k > 0) {
                        for (int e = prob.foDeltaOffset[base + k]; e < prob.foDeltaOffset[base + k + 1]; ++e) {
                            expFoD[prob.foDeltaNode[e]] += static_cast<double>(prob.foDeltaVal[e]) * pD[base + k];
                        }
                    }
                }
            }
            auto dualLoadD = [&](double ef) -> double {
                double wl = static_cast<double>(wLow);
                return wl * softplusD(ef - 1.0, static_cast<double>(tauFo)) +
                       (1.0 - wl) * softplusD(ef - static_cast<double>(fDrive), static_cast<double>(tauFo));
            };
            auto readLitD = [&](int lit, double & aO, double & sO) {
                int u = lit >> 1;
                if (u == 0) { aO = 0.0; sO = 0.0; return; }
                if (u <= nPIs) {
                    if (piPhaseAware && (lit & 1)) {
                        double ld = dualLoadD(expFoD[u]);
                        aO = static_cast<double>(piAlpha) * ld;
                        sO = ld;
                    } else { aO = 0.0; sO = 0.0; }
                    return;
                }
                aO = arrD[u]; sO = slewD[u];
            };
            const auto & hf0 = *prob.f0;
            const auto & hf1 = *prob.f1;
            const auto & houts = *prob.outs;
            for (int l = 1; l <= maxLv; ++l) {
                for (int v = lvOff[l]; v < lvOff[l + 1]; ++v) {
                    double ldV = dualLoadD(expFoD[v]);
                    int m = prob.isRegionRoot[v];
                    if (m < 0) {
                        double a0, s0, a1, s1;
                        readLitD(hf0[v], a0, s0); readLitD(hf1[v], a1, s1);
                        double aIn = lse2D(a0, a1, chkGamma), sIn = lse2D(s0, s1, chkGammaS);
                        arrD[v] = aIn + 1.0 + static_cast<double>(alpha) * ldV * (1.0 + static_cast<double>(beta) * sIn);
                        slewD[v] = ldV;
                    } else {
                        int K = prob.candCount[m], base = m * maxK;
                        double aMix = 0.0, sMix = 0.0;
                        for (int k = 0; k < K; ++k) {
                            int slot = base + k, wLit = prob.candWireLit[slot];
                            double aK, sOutK;
                            if (wLit >= 0) {
                                readLitD(wLit, aK, sOutK);
                            } else {
                                int nG = prob.candNumGates[slot], gBase = slot * kGradMaxSubGates;
                                double gaA[kGradMaxSubGates], gaS[kGradMaxSubGates];
                                for (int g = 0; g < nG; ++g) {
                                    const SubGate & sg = prob.candSubGates[gBase + g];
                                    double a0, s0, a1, s1;
                                    if (sg.src0 >= 0) readLitD(sg.src0, a0, s0);
                                    else { a0 = gaA[-1 - sg.src0]; s0 = gaS[-1 - sg.src0]; }
                                    if (sg.src1 >= 0) readLitD(sg.src1, a1, s1);
                                    else { a1 = gaA[-1 - sg.src1]; s1 = gaS[-1 - sg.src1]; }
                                    double aIn = lse2D(a0, a1, chkGamma), sIn = lse2D(s0, s1, chkGammaS);
                                    double ldG = (g == nG - 1) ? ldV : static_cast<double>(sg.load);
                                    gaA[g] = aIn + 1.0 + static_cast<double>(alpha) * ldG * (1.0 + static_cast<double>(beta) * sIn);
                                    gaS[g] = ldG;
                                }
                                aK = gaA[nG - 1]; sOutK = ldV;
                            }
                            aMix += pD[slot] * aK;
                            sMix += pD[slot] * sOutK;
                        }
                        arrD[v] = aMix; slewD[v] = sMix;
                    }
                }
            }
            std::vector<double> poD(nPOs);
            double poMx = -1e30;
            for (int i = 0; i < nPOs; ++i) {
                double a, s; readLitD(houts[i], a, s); poD[i] = a;
                if (a > poMx) poMx = a;
            }
            double wnsSE = 0.0, tnsS = 0.0;
            for (int i = 0; i < nPOs; ++i) {
                wnsSE += std::exp((poD[i] - poMx) / chkGamma);
                tnsS += softplusD(poD[i] - tTarget, chkGamma);
            }
            double wns = poMx + chkGamma * std::log(std::max(wnsSE, 1e-30));
            double tns = tnsS / static_cast<double>(poNorm);
            double invV0 = 1.0 / static_cast<double>(nNodes);
            double areaL = 0.0, discL = 0.0, foL = 0.0;
            for (int m = 0; m < M; ++m) {
                int K = prob.candCount[m], base = m * maxK;
                double ea = 0.0, sp2 = 0.0;
                for (int k = 0; k < K; ++k) {
                    ea += pD[base + k] * static_cast<double>(hCandDeltaArea[base + k]);
                    sp2 += pD[base + k] * pD[base + k];
                }
                areaL += static_cast<double>(lamArea) * ea * invV0;
                discL += static_cast<double>(chkDisc) * (1.0 - sp2) * invV0;
            }
            if (lamFo > 0.0f) {
                for (int u = 1; u < nObjs; ++u) {
                    double bU = std::max(static_cast<double>(prob.foBase[u]), static_cast<double>(fTh));
                    double sp = softplusD(expFoD[u] - bU, static_cast<double>(tauFo));
                    foL += static_cast<double>(lamFo) * sp * invV0;
                }
            }
            return static_cast<double>(chkT1) * (tns / depth0) +
                   static_cast<double>(chkT2) * (wns / depth0) + areaL + foL + discL;
        };

        std::vector<int> sampleM;
        for (int m = 0; m < M && static_cast<int>(sampleM.size()) < 8; ++m) {
            bool hasWire = false;
            for (int k = 1; k < prob.candCount[m]; ++k)
                if (prob.candWireLit[m * maxK + k] >= 0) hasWire = true;
            if (hasWire) sampleM.push_back(m);
        }
        int stride = std::max(1, M / 32);
        for (int m = 0; m < M && static_cast<int>(sampleM.size()) < 32; m += stride) {
            if (std::find(sampleM.begin(), sampleM.end(), m) == sampleM.end()) sampleM.push_back(m);
        }

        // P0-3: Exact fp64 central FD check at 2 temperature points using global L2 relative error
        // (no absErr <= 1e-7 masking), printing every tested component (ana, num).
        struct TempPoint {
            const char * name;
            float tauP;
            float gamma;
            float gammaS;
            float discLam;
        };
        const TempPoint tPoints[2] = {
            {"T1_warm", 1.0f, 1.5f * tau0, 1.0f, 0.0f},
            {"T2_sharp", 0.5f, 0.5f * tau0, 0.5f, params.discLam},
        };
        const double epsFD = 1e-6;
        bool allPointsPass = true;
        double worstGlobalRel = 0.0, worstMaxAbs = 0.0;
        int totalTested = 0;
        for (const auto & tp : tPoints) {
            // Re-init deterministic varied logits for each temperature point
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < prob.candCount[m]; ++k) {
                    float val = (k == 0) ? 0.5f : (0.1f * static_cast<float>((m * 7 + k * 3) % 11) - 0.5f);
                    hLogits[m * maxK + k] = val;
                    zD[m * maxK + k] = static_cast<double>(val);
                }
            }
            CHECK_CUDA(cudaMemcpy(d_logits, hLogits.data(), MK * sizeof(float), cudaMemcpyHostToDevice));
            chkTauP = tp.tauP; chkGamma = tp.gamma; chkGammaS = tp.gammaS;
            chkT1 = 0.6f * wTotal; chkT2 = 0.4f * wTotal; chkDisc = tp.discLam;

            (void)runStep(chkTauP, chkGamma, chkGammaS, chkGamma, chkT1, chkT2, chkDisc, true, false, 1, true);
            CHECK_CUDA(cudaMemcpy(hAnaGrad.data(), d_gLogits, MK * sizeof(float), cudaMemcpyDeviceToHost));

            double sumSqDiff = 0.0, sumSqNum = 0.0, maxAbs = 0.0;
            int worstM = -1, worstK = -1;
            double worstAna = 0.0, worstNum = 0.0;
            int tested = 0;
            for (int m : sampleM) {
                for (int k = 0; k < prob.candCount[m]; ++k) {
                    int slot = m * maxK + k;
                    double origZ = zD[slot];
                    zD[slot] = origZ + epsFD;
                    double lp = evalLossDouble();
                    zD[slot] = origZ - epsFD;
                    double lm = evalLossDouble();
                    zD[slot] = origZ;

                    double numG = (lp - lm) / (2.0 * epsFD);
                    double anaG = static_cast<double>(hAnaGrad[slot]);
                    double diff = anaG - numG;
                    double absErr = std::fabs(diff);
                    sumSqDiff += diff * diff;
                    sumSqNum += numG * numG;
                    if (absErr > maxAbs) {
                        maxAbs = absErr;
                        worstM = m; worstK = k; worstAna = anaG; worstNum = numG;
                    }
                    printf("  grad-comp [%s] m=%d k=%d wire=%d ana=%+.8e num=%+.8e diff=%+.3e\n",
                           tp.name, m, k, (prob.candWireLit[slot] >= 0 ? 1 : 0), anaG, numG, diff);
                    tested++;
                }
            }
            double globalRel = std::sqrt(sumSqDiff) / std::max(std::sqrt(sumSqNum), 1e-9);
            bool ptPass = (tested > 0) && std::isfinite(globalRel) && std::isfinite(maxAbs) && (globalRel < 1e-4);
            if (!ptPass) allPointsPass = false;
            if (globalRel > worstGlobalRel) worstGlobalRel = globalRel;
            if (maxAbs > worstMaxAbs) worstMaxAbs = maxAbs;
            totalTested += tested;
            printf("rw4b-grad CHECK [%s] (mode=%s lamA=%.2f): M=%d tested=%d global_l2_rel_err=%.3e max_abs_err=%.3e (worst m=%d k=%d wire=%d ana=%.6e num=%.6e) [%s]\n",
                   tp.name, (params.deterministic ? "det" : "fast_cuda"), params.gradLamArea, M, tested, globalRel, maxAbs, worstM, worstK,
                   (worstM >= 0 ? (prob.candWireLit[worstM * maxK + worstK] >= 0 ? 1 : 0) : 0),
                   worstAna, worstNum, (ptPass ? "PASS<1e-4" : "FAIL"));
        }
        stats.gradCheckTested = totalTested;
        stats.gradCheckMaxRelErr = worstGlobalRel;
        stats.gradCheckMaxAbsErr = worstMaxAbs;
        stats.gradCheckPassed = allPointsPass && (totalTested > 0);
        if (!stats.gradCheckPassed) {
            fprintf(stderr, "FATAL: rw4b-grad CHECK FAILED (tested=%d worst_l2_rel=%.3e)\n",
                    totalTested, worstGlobalRel);
            std::exit(2);
        }

        // Reset logits to warm-start before real optimization
        initWarmLogits(hLogits);
        CHECK_CUDA(cudaMemcpy(d_logits, hLogits.data(), MK * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Main Inner Joint Gradient Loop (3-Stage Annealing Schedule, parameterized tauPFinal & T=1 consistent)
    const int T = std::max(1, params.gradSteps);
    float lastTauP = 1.0f;
    float midTauP = 1.0f - (1.0f - tauPFinal) * (0.30f / 0.55f);
    float tracePoNorm = 1.0f;
    auto traceObjective = [&](int step) {
        const float trainingPoNorm = poNorm;
        poNorm = tracePoNorm;
        runStep(1.0f, tau0, 0.7f, tau0, 0.5f * wTotal, 0.5f * wTotal, params.discLam,
                false, false, 1, step == 0, step);
        tracePoNorm = poNorm;
        poNorm = trainingPoNorm;
    };
    if (!params.menuGreedy) {
        if (params.gradTrace) traceObjective(0);
        for (int t = 1; t <= T; ++t) {
            float frac = (T == 1) ? 0.0f : (static_cast<float>(t - 1) / static_cast<float>(T - 1));
            float t1, t2, gamma, gammaS, tauP, discLam;
            if (frac <= 0.40f) {
                t1 = 0.85f * wTotal;
                t2 = 0.15f * wTotal;
                gamma = 1.5f * tau0;
                gammaS = 1.0f;
                tauP = 1.0f;
                discLam = 0.0f;
            } else if (frac <= 0.72f) {
                float u = (frac - 0.40f) / 0.32f;
                t1 = (0.85f - 0.45f * u) * wTotal;
                t2 = wTotal - t1;
                gamma = (1.5f - 0.5f * u) * tau0;
                gammaS = 1.0f - 0.3f * u;
                tauP = 1.0f - (1.0f - midTauP) * u;
                discLam = 0.35f * params.discLam * u;
            } else {
                float u = (frac - 0.72f) / 0.28f;
                t1 = (0.40f - 0.15f * u) * wTotal;
                t2 = wTotal - t1;
                gamma = (1.0f - 0.5f * u) * tau0;
                gammaS = 0.7f - 0.3f * u;
                tauP = midTauP - (midTauP - tauPFinal) * u;
                discLam = (0.35f + 0.65f * u) * params.discLam;
            }
            lastTauP = tauP;
            double loss = runStep(tauP, gamma, gammaS, gamma, t1, t2, discLam, true, true, t, t == 1);
            if (t == 1) stats.initLoss = loss;
            if (t == T) stats.finalLoss = loss;
            if (params.gradTrace && (t == T / 3 || t == 2 * T / 3 || t == T)) traceObjective(t);
        }
    } // !params.menuGreedy

    // Final probabilities at final scheduled temperature (consistent for T=1 as well)
    k_init_exp_fo<<<(nObjs + kGradBlock - 1) / kGradBlock, kGradBlock>>>(nObjs, d_foBase, d_expFo);
    k_softmax_and_exp_fo<<<(M + kGradBlock - 1) / kGradBlock, kGradBlock>>>(
        M, maxK, lastTauP, d_candCount, d_logits, d_foDeltaOffset, d_foDeltaNode, d_foDeltaVal, d_prob, d_expFo);
    CHECK_CUDA(cudaDeviceSynchronize());
    auto tLoop1 = std::chrono::steady_clock::now();
    stats.msGradLoop = std::chrono::duration<double, std::milli>(tLoop1 - tLoop0).count();

    // Compute average max probability for diagnostics
    auto tD2H0 = std::chrono::steady_clock::now();
    std::vector<float> hProb(MK, 0.0f);
    CHECK_CUDA(cudaMemcpy(hProb.data(), d_prob, MK * sizeof(float), cudaMemcpyDeviceToHost));
    auto tD2H1 = std::chrono::steady_clock::now();
    stats.msD2H = std::chrono::duration<double, std::milli>(tD2H1 - tD2H0).count();
    if (params.cpuGpuParity) stats.finalProb = hProb;
    double sumMaxP = 0.0;
    for (int m = 0; m < M; ++m) {
        float mp = 0.0f;
        for (int k = 0; k < prob.candCount[m]; ++k)
            if (hProb[m * maxK + k] > mp) mp = hProb[m * maxK + k];
        sumMaxP += mp;
    }
    stats.avgMaxProb = static_cast<float>(sumMaxP / static_cast<double>(M));

    // P1-C6 Assertion: All no-op (discChoice = 0) hard forward MUST match depth0 within 1e-3
    {
        CHECK_CUDA(cudaMemset(d_discChoice, 0, M * sizeof(int)));
        k_init_exp_fo<<<(nObjs + kGradBlock - 1) / kGradBlock, kGradBlock>>>(nObjs, d_foBase, d_expFo);
        for (int l = 1; l <= maxLv; ++l) {
            int cnt = lvOff[l + 1] - lvOff[l];
            if (cnt <= 0) continue;
            k_fwd_level_hard<<<(cnt + kGradBlock - 1) / kGradBlock, kGradBlock>>>(
                lvOff[l], cnt, nPIs, maxK, alpha, piAlpha, beta, fDrive, wLow, piPhaseAware,
                d_f0, d_f1, d_isRegionRoot, d_discChoice, d_candWireLit, d_candNumGates,
                d_candSubGates, d_expFo, d_arr, d_slew);
        }
        k_extract_po_arr<<<(nPOs + kGradBlock - 1) / kGradBlock, kGradBlock>>>(
            nPOs, nPIs, piAlpha, tauFo, fDrive, wLow, piPhaseAware, true, d_outs, d_expFo, d_arr, d_slew, d_poArr);
        CHECK_CUDA(cudaMemcpy(hPoArr.data(), d_poArr, nPOs * sizeof(float), cudaMemcpyDeviceToHost));
        float dHardNoop = hPoArr[0];
        for (int i = 1; i < nPOs; ++i)
            if (hPoArr[i] > dHardNoop) dHardNoop = hPoArr[i];
        if (std::fabs(dHardNoop - depth0) >= 1e-3f * std::max(1.0f, depth0)) {
            fprintf(stderr, "FATAL rw4b-grad all-noop assertion failed: dHardNoop=%.6f vs depth0=%.6f (diff=%.6e)\n",
                    dHardNoop, depth0, std::fabs(dHardNoop - depth0));
            std::abort();
        }
    }

    // Module 5.4 + Phase 2 (P0-2): GPU Multi-Threshold Discrete Line Search with Unified Per-Theta Guard
    // Evaluates each theta AFTER applying the live fanout-spike guard so adpDelta and monotonicity (dHard <= D0)
    // reflect the exact subset that will be committed.
    // Parse configurable theta list (default: 0.35,0.50,0.65,0.75,0.85,0.92,0.96,0.985)
    std::vector<float> thetas;
    if (!params.menuGreedy) {
        std::stringstream ss(params.gradThetas);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) {
                try {
                    float v = std::stof(tok);
                    if (std::isfinite(v)) thetas.push_back(v);
                } catch (...) {
                    fprintf(stderr, "rw4b-grad: ignoring invalid theta token '%s'\n", tok.c_str());
                }
            }
        }
        if (thetas.empty()) thetas = {0.35f, 0.50f, 0.65f, 0.75f, 0.85f, 0.92f, 0.96f, 0.985f};
    }
    std::vector<int> tmpChoices(M, 0);
    auto keepProposal = [&](float theta, float preGuardDelay, float delay, int deltaAnd, int raw, int rejected) {
        if (raw == rejected || !std::isfinite(delay) || delay > depth0 + 1e-3f) return;
        const float score = discreteScore(delay, depth0, deltaAnd, nNodes, wTotal);
        if (!std::isfinite(score) || score >= -1e-7f) return;
        for (const auto & proposal : stats.proposals) {
            if (proposal.choices == tmpChoices) return;
        }
        const auto pos = std::find_if(stats.proposals.begin(), stats.proposals.end(),
                                     [&](const DiscProposal & proposal) { return score < proposal.score - 1e-7f; });
        if (pos == stats.proposals.end() && static_cast<int>(stats.proposals.size()) >= params.rebuildTopK) return;
        stats.proposals.insert(pos, {tmpChoices, score, theta, preGuardDelay, delay, raw, rejected});
        if (static_cast<int>(stats.proposals.size()) > params.rebuildTopK) stats.proposals.pop_back();
    };

    auto evalHardDelayFromChoices = [&](const std::vector<int> & choices, int & outDa) -> float {
        int hDa = 0;
        if (params.deterministic) {
            for (int u = 0; u < nObjs; ++u) hExpFoDet[u] = static_cast<float>(prob.foBase[u]);
            for (int m = 0; m < M; ++m) {
                int ck = choices[m];
                if (ck > 0) {
                    int slot = m * maxK + ck;
                    hDa += prob.candDeltaAnd[slot];
                    for (int e = prob.foDeltaOffset[slot]; e < prob.foDeltaOffset[slot + 1]; ++e) {
                        hExpFoDet[prob.foDeltaNode[e]] += static_cast<float>(prob.foDeltaVal[e]);
                    }
                }
            }
            CHECK_CUDA(cudaMemcpy(d_discChoice, choices.data(), M * sizeof(int), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_expFo, hExpFoDet.data(), nObjs * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            CHECK_CUDA(cudaMemcpy(d_discChoice, choices.data(), M * sizeof(int), cudaMemcpyHostToDevice));
            k_init_exp_fo<<<(nObjs + kGradBlock - 1) / kGradBlock, kGradBlock>>>(nObjs, d_foBase, d_expFo);
            CHECK_CUDA(cudaMemset(d_totalDeltaAnd, 0, sizeof(int)));
            k_preset_choice_and_exp_fo<<<(M + kGradBlock - 1) / kGradBlock, kGradBlock>>>(
                M, maxK, d_discChoice, d_candDeltaAnd, d_foDeltaOffset, d_foDeltaNode, d_foDeltaVal,
                d_expFo, d_totalDeltaAnd);
            CHECK_CUDA(cudaMemcpy(&hDa, d_totalDeltaAnd, sizeof(int), cudaMemcpyDeviceToHost));
        }
        for (int l = 1; l <= maxLv; ++l) {
            int cnt = lvOff[l + 1] - lvOff[l];
            if (cnt <= 0) continue;
            k_fwd_level_hard<<<(cnt + kGradBlock - 1) / kGradBlock, kGradBlock>>>(
                lvOff[l], cnt, nPIs, maxK, alpha, piAlpha, beta, fDrive, wLow, piPhaseAware,
                d_f0, d_f1, d_isRegionRoot, d_discChoice, d_candWireLit, d_candNumGates,
                d_candSubGates, d_expFo, d_arr, d_slew);
        }
        k_extract_po_arr<<<(nPOs + kGradBlock - 1) / kGradBlock, kGradBlock>>>(
            nPOs, nPIs, piAlpha, tauFo, fDrive, wLow, piPhaseAware, true, d_outs, d_expFo, d_arr, d_slew, d_poArr);
        CHECK_CUDA(cudaMemcpy(hPoArr.data(), d_poArr, nPOs * sizeof(float), cudaMemcpyDeviceToHost));
        float dHard = hPoArr[0];
        for (int i = 1; i < nPOs; ++i)
            if (hPoArr[i] > dHard) dHard = hPoArr[i];
        outDa = hDa;
        return dHard;
    };

    for (size_t thIdx = 0; thIdx < thetas.size(); ++thIdx) {
        float th = thetas[thIdx];
        int rawCnt = 0;
        for (int m = 0; m < M; ++m) {
            int K = prob.candCount[m];
            int base = m * maxK;
            int bestK = 0;
            float bestP = th;
            for (int k = 1; k < K; ++k) {
                float pk = hProb[base + k];
                if (pk >= bestP) { bestP = pk; bestK = k; }
            }
            tmpChoices[m] = bestK;
            if (bestK > 0) rawCnt++;
        }
        if (rawCnt == 0) continue;

        int daPre = 0;
        float dHardPre = evalHardDelayFromChoices(tmpChoices, daPre);

        int rejCnt = 0;
        int hDa = daPre;
        float dHard = dHardPre;
        if (guardFn) {
            rejCnt = guardFn(tmpChoices, hProb);
            if (rejCnt > 0) {
                dHard = evalHardDelayFromChoices(tmpChoices, hDa);
            }
        }

        if (!params.diagDumpDir.empty()) {
            const float scDiag = discreteScore(dHard, depth0, hDa, nNodes, wTotal);
            stats.diagProposals.push_back({"theta_" + std::to_string(thIdx),
                {tmpChoices, scDiag, th, dHardPre, dHard, rawCnt, rejCnt}, hDa});
        }
        keepProposal(th, dHardPre, dHard, hDa, rawCnt, rejCnt);
    }

    // Stage B v5 A2: Independent pure-gradient high-threshold backup queue (never crowds primary Top-K)
    if (params.gradHighThetaBackup && !params.menuGreedy) {
        const float backupThetas[4] = {0.92f, 0.96f, 0.985f, 0.995f};
        for (int bi = 0; bi < 4; ++bi) {
            float th = backupThetas[bi];
            int rawCnt = 0;
            for (int m = 0; m < M; ++m) {
                int K = prob.candCount[m];
                int base = m * maxK;
                int bestK = 0;
                float bestP = th;
                for (int k = 1; k < K; ++k) {
                    float pk = hProb[base + k];
                    if (pk >= bestP) { bestP = pk; bestK = k; }
                }
                tmpChoices[m] = bestK;
                if (bestK > 0) rawCnt++;
            }
            if (rawCnt == 0) continue;
            int daPre = 0;
            float dHardPre = evalHardDelayFromChoices(tmpChoices, daPre);
            int rejCnt = 0;
            int hDa = daPre;
            float dHard = dHardPre;
            if (guardFn) {
                rejCnt = guardFn(tmpChoices, hProb);
                if (rejCnt > 0) {
                    dHard = evalHardDelayFromChoices(tmpChoices, hDa);
                }
            }
            if (!params.diagDumpDir.empty()) {
                const float scDiag = discreteScore(dHard, depth0, hDa, nNodes, wTotal);
                stats.diagProposals.push_back({"backup_" + std::to_string(bi),
                    {tmpChoices, scDiag, th, dHardPre, dHard, rawCnt, rejCnt}, hDa});
            }
            if (rawCnt == rejCnt || !std::isfinite(dHard) || dHard > depth0 + 1e-3f) continue;
            const float sc = discreteScore(dHard, depth0, hDa, nNodes, wTotal);
            if (!std::isfinite(sc) || sc >= -1e-7f) continue;
            bool dup = false;
            for (const auto & p0 : stats.proposals) if (p0.choices == tmpChoices) { dup = true; break; }
            for (const auto & p1 : stats.backupProposals) if (p1.choices == tmpChoices) { dup = true; break; }
            if (!dup) {
                stats.backupProposals.push_back({tmpChoices, sc, th, dHardPre, dHard, rawCnt, rejCnt});
            }
        }
        std::sort(stats.backupProposals.begin(), stats.backupProposals.end(),
                  [](const DiscProposal & a, const DiscProposal & b) {
                      if (a.score != b.score) return a.score < b.score;
                      return a.theta > b.theta;
                  });
        if (stats.backupProposals.size() > 3) stats.backupProposals.resize(3);
    }

    // V6 Diag 1+2: Fixed-menu extra proposals (noop, menu_greedy, and 8 gradient-guided samples)
    if (!params.diagDumpDir.empty()) {
        // 1. noop
        {
            std::vector<int> noopChoices(M, 0);
            stats.diagProposals.push_back({"noop", {noopChoices, 0.0f, 1.0f, depth0, depth0, 0, 0}, 0});
        }
        // 2. menu_greedy on the exact same menu + guard
        {
            int rawCnt = 0;
            for (int m = 0; m < M; ++m) {
                tmpChoices[m] = prob.candWarmBestK[m];
                if (tmpChoices[m] > 0) rawCnt++;
            }
            int daPre = 0;
            float dHardPre = evalHardDelayFromChoices(tmpChoices, daPre);
            int rejCnt = 0, hDa = daPre;
            float dHard = dHardPre;
            if (guardFn && rawCnt > 0) {
                std::vector<float> uniformProb(MK, 1.0f);
                rejCnt = guardFn(tmpChoices, uniformProb);
                if (rejCnt > 0) dHard = evalHardDelayFromChoices(tmpChoices, hDa);
            }
            const float scDiag = discreteScore(dHard, depth0, hDa, nNodes, wTotal);
            stats.diagProposals.push_back({"menu_greedy",
                {tmpChoices, scDiag, 0.0f, dHardPre, dHard, rawCnt, rejCnt}, hDa});
        }
        // 3. 8 deterministic gradient-guided stochastic perturbations drawn from hProb
        if (!params.menuGreedy) {
            for (int s = 0; s < 8; ++s) {
                uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(s + 1) * 0xbf58476d1ce4e5b9ULL);
                auto nextF = [&]() -> float {
                    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                    uint64_t r = rng * 2685821657736338717ULL;
                    return static_cast<float>((r >> 40) & 0xFFFFFFULL) / static_cast<float>(0x1000000ULL);
                };
                // Vary sharpening exponent across samples (0.75, 1.0, 1.5, 2.0) to span exploration & exploitation
                const float sharps[8] = {0.75f, 1.0f, 1.0f, 1.25f, 1.5f, 1.5f, 2.0f, 2.5f};
                float gammaSharp = sharps[s];
                int rawCnt = 0;
                for (int m = 0; m < M; ++m) {
                    int K = prob.candCount[m];
                    int base = m * maxK;
                    float w[kGradMaxK];
                    float sumW = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        w[k] = powf(std::max(0.0f, hProb[base + k]), gammaSharp);
                        sumW += w[k];
                    }
                    float u = nextF() * sumW;
                    int pick = 0;
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        acc += w[k];
                        if (u <= acc) { pick = k; break; }
                    }
                    tmpChoices[m] = pick;
                    if (pick > 0) rawCnt++;
                }
                int daPre = 0;
                float dHardPre = evalHardDelayFromChoices(tmpChoices, daPre);
                int rejCnt = 0, hDa = daPre;
                float dHard = dHardPre;
                if (guardFn && rawCnt > 0) {
                    rejCnt = guardFn(tmpChoices, hProb);
                    if (rejCnt > 0) dHard = evalHardDelayFromChoices(tmpChoices, hDa);
                }
                const float scDiag = discreteScore(dHard, depth0, hDa, nNodes, wTotal);
                stats.diagProposals.push_back({"sample_" + std::to_string(s),
                    {tmpChoices, scDiag, -gammaSharp, dHardPre, dHard, rawCnt, rejCnt}, hDa});
            }
        }
    }

    // Phase 5 (P0-D) + P1-3 (--menu-greedy): guarded Stage A greedy local ADP choice on Stage B's fixed menu
    if (params.stageAFallback || params.menuGreedy) {
        int rawCnt = 0;
        for (int m = 0; m < M; ++m) {
            tmpChoices[m] = prob.candWarmBestK[m];
            if (tmpChoices[m] > 0) rawCnt++;
        }
        if (rawCnt > 0) {
            int daPre = 0;
            float dHardPre = evalHardDelayFromChoices(tmpChoices, daPre);
            int rejCnt = 0;
            int hDa = daPre;
            float dHard = dHardPre;
            if (guardFn) {
                std::vector<float> uniformProb(MK, 1.0f);
                rejCnt = guardFn(tmpChoices, uniformProb);
                if (rejCnt > 0) {
                    dHard = evalHardDelayFromChoices(tmpChoices, hDa);
                }
            }
            keepProposal(0.0f, dHardPre, dHard, hDa, rawCnt, rejCnt);
        }
    }

    auto tLoop2 = std::chrono::steady_clock::now();
    stats.msDiscSearch = std::chrono::duration<double, std::milli>(tLoop2 - tLoop1).count();

    // Free device buffers
    cudaFree(d_f0); cudaFree(d_f1); cudaFree(d_outs); cudaFree(d_foBase);
    cudaFree(d_regionRoot); cudaFree(d_isRegionRoot); cudaFree(d_candCount);
    cudaFree(d_candDeltaAnd); cudaFree(d_candDeltaArea); cudaFree(d_candWireLit); cudaFree(d_candNumGates);
    cudaFree(d_candSubGates); cudaFree(d_foDeltaOffset); cudaFree(d_foDeltaNode); cudaFree(d_foDeltaVal);
    cudaFree(d_discChoice); cudaFree(d_totalDeltaAnd);
    cudaFree(d_logits); cudaFree(d_prob); cudaFree(d_adamM); cudaFree(d_adamV); cudaFree(d_gLogits);
    cudaFree(d_expFo); cudaFree(d_arr); cudaFree(d_slew); cudaFree(d_slewIn); cudaFree(d_fwdW);
    cudaFree(d_candArr); cudaFree(d_candOutSlew); cudaFree(d_candRootInSlew); cudaFree(d_candFwdW);
    cudaFree(d_gArr); cudaFree(d_gSlew); cudaFree(d_gPiNegArr); cudaFree(d_gPiNegSlew); cudaFree(d_gFo);
    cudaFree(d_poArr); cudaFree(d_lossBuf);
    return stats;
}

// =========================================================================
// Stage B v5 Phase 3: Same-Algorithm OpenMP Multi-Threaded Pure-CPU Solver
// =========================================================================
GradSolveStats solveJointGradCPU(const GradProblem & prob, const Rw4BParams & params,
                                 const DiscGuardFn & guardFn) {
    GradSolveStats stats;
    const int M = prob.M;
    const int nPIs = prob.nPIs, nPOs = prob.nPOs, nObjs = prob.nObjs, nNodes = prob.nNodes, maxLv = prob.maxLv;
    if (M <= 0 || nNodes <= 0 || nPOs <= 0) return stats;

    const float alpha = params.fanoutAlpha;
    const float piAlpha = params.piFanoutAlpha;
    const float beta = params.slewBeta;
    const float wTotal = params.adpW;
    const float lamArea = params.gradLamArea;
    const float foIncLam = params.foIncLam;
    const float foIncTh = params.foIncTh;
    const float tauFo = params.gradTauFo;
    const float fDrive = params.foDriveKnee;
    const float wLow = params.foLowWeight;
    const float stepClip = params.gradStepClip;
    const float tauPFinal = params.gradTauPFinal;
    const bool piPhaseAware = params.piPhaseAware;
    const float depth0 = std::max(1.0f, prob.depth0);
    const float tau0 = std::max(0.5f, prob.tau0);
    const float tTarget = params.tnsRho * depth0;
    const float lr = params.gradLr;
    const int maxK = prob.maxK;
    const int MK = M * maxK;

    const auto & f0 = *prob.f0;
    const auto & f1 = *prob.f1;
    const auto & outs = *prob.outs;
    const auto & lvOff = *prob.lvOff;

    auto spF = [](float x, float tau) -> float {
        float z = x / tau;
        if (z > 20.0f) return x;
        if (z < -20.0f) return 0.0f;
        return tau * std::log1p(std::exp(z));
    };
    auto sigF = [](float x, float tau) -> float {
        float z = x / tau;
        if (z > 20.0f) return 1.0f;
        if (z < -20.0f) return 0.0f;
        return 1.0f / (1.0f + std::exp(-z));
    };
    auto ldSmooth = [&](float fo) -> float {
        return wLow * spF(fo - 1.0f, tauFo) + (1.0f - wLow) * spF(fo - fDrive, tauFo);
    };
    auto ldDeriv = [&](float fo) -> float {
        return wLow * sigF(fo - 1.0f, tauFo) + (1.0f - wLow) * sigF(fo - fDrive, tauFo);
    };
    auto ldHard = [&](float fo) -> float {
        float h1 = fo > 1.0f ? (fo - 1.0f) : 0.0f;
        float h2 = fo > fDrive ? (fo - fDrive) : 0.0f;
        return wLow * h1 + (1.0f - wLow) * h2;
    };
    auto lse2W = [](float a, float b, float g, float & w0, float & w1) -> float {
        float m = a >= b ? a : b;
        float e0 = std::exp((a - m) / g), e1 = std::exp((b - m) / g);
        float s = e0 + e1;
        w0 = e0 / s; w1 = e1 / s;
        return m + g * std::log(s);
    };

    std::vector<float> logits(MK, 0.0f), probArr(MK, 0.0f), adamM(MK, 0.0f), adamV(MK, 0.0f), gLogits(MK, 0.0f);
    for (int m = 0; m < M; ++m) {
        logits[m * maxK + 0] = params.gradZ0;
    }

    std::vector<float> expFo(nObjs, 0.0f), arr(nObjs, 0.0f), slew(nObjs, 0.0f), slewIn(nObjs, 0.0f);
    std::vector<float> fwdW(nObjs * 4, 0.0f);
    std::vector<float> candArr(MK, 0.0f), candOutSlew(MK, 0.0f), candRootInSlew(MK, 0.0f);
    std::vector<float> candFwdW(MK * kGradMaxSubGates * 2, 0.0f);
    std::vector<float> gArr(nObjs, 0.0f), gSlew(nObjs, 0.0f), gPiNegArr(nPIs + 1, 0.0f), gPiNegSlew(nPIs + 1, 0.0f), gFo(nObjs, 0.0f);
    std::vector<float> poArr(nPOs, 0.0f);

    int nThreads = 1;
#ifdef _OPENMP
    nThreads = omp_get_max_threads();
#endif
    // Thread-local buffers for contention-free CSR fanout & backward adjoint reduction
    std::vector<std::vector<float>> tlExpFo(nThreads, std::vector<float>(nObjs, 0.0f));
    std::vector<std::vector<float>> tlGArr(nThreads, std::vector<float>(nObjs, 0.0f));
    std::vector<std::vector<float>> tlGSlew(nThreads, std::vector<float>(nObjs, 0.0f));
    std::vector<std::vector<float>> tlGPiA(nThreads, std::vector<float>(nPIs + 1, 0.0f));
    std::vector<std::vector<float>> tlGPiS(nThreads, std::vector<float>(nPIs + 1, 0.0f));

    auto readLit = [&](int lit, float & aOut, float & sOut) {
        int u = lit >> 1;
        if (u == 0) { aOut = 0.0f; sOut = 0.0f; return; }
        if (u <= nPIs) {
            if (piPhaseAware && (lit & 1)) {
                float ld = ldSmooth(expFo[u]);
                aOut = piAlpha * ld; sOut = ld;
            } else { aOut = 0.0f; sOut = 0.0f; }
            return;
        }
        aOut = arr[u]; sOut = slew[u];
    };

    float poNorm = 1.0f;
    auto tLoop0 = std::chrono::steady_clock::now();

    const int T = std::max(1, params.gradSteps);
    float lastTauP = 1.0f;
    float midTauP = 1.0f - (1.0f - tauPFinal) * (0.30f / 0.55f);

    if (!params.menuGreedy) {
        for (int t = 1; t <= T; ++t) {
            float frac = (T == 1) ? 0.0f : (static_cast<float>(t - 1) / static_cast<float>(T - 1));
            float t1, t2, gamma, gammaS, tauP, discLam;
            if (frac <= 0.40f) {
                t1 = 0.85f * wTotal; t2 = 0.15f * wTotal; gamma = 1.5f * tau0; gammaS = 1.0f; tauP = 1.0f; discLam = 0.0f;
            } else if (frac <= 0.72f) {
                float u = (frac - 0.40f) / 0.32f;
                t1 = (0.85f - 0.45f * u) * wTotal; t2 = wTotal - t1;
                gamma = (1.5f - 0.5f * u) * tau0; gammaS = 1.0f - 0.3f * u;
                tauP = 1.0f - (1.0f - midTauP) * u; discLam = 0.35f * params.discLam * u;
            } else {
                float u = (frac - 0.72f) / 0.28f;
                t1 = (0.40f - 0.15f * u) * wTotal; t2 = wTotal - t1;
                gamma = (1.0f - 0.5f * u) * tau0; gammaS = 0.7f - 0.3f * u;
                tauP = midTauP - (midTauP - tauPFinal) * u; discLam = (0.35f + 0.65f * u) * params.discLam;
            }
            lastTauP = tauP;

            // 1. Softmax + expected fanout
            for (int u = 0; u < nObjs; ++u) expFo[u] = static_cast<float>(prob.foBase[u]);
#ifdef _OPENMP
#pragma omp parallel if(M >= 256)
#endif
            {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                auto & locFo = tlExpFo[tid];
                if (nThreads > 1 && M >= 256) std::fill(locFo.begin(), locFo.end(), 0.0f);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int m = 0; m < M; ++m) {
                    int K = prob.candCount[m], base = m * maxK;
                    float mx = logits[base];
                    for (int k = 1; k < K; ++k) if (logits[base + k] > mx) mx = logits[base + k];
                    float sumE = 0.0f;
                    for (int k = 0; k < K; ++k) { probArr[base + k] = std::exp((logits[base + k] - mx) / tauP); sumE += probArr[base + k]; }
                    float invS = 1.0f / sumE;
                    for (int k = 0; k < K; ++k) {
                        float pk = probArr[base + k] * invS;
                        probArr[base + k] = pk;
                        if (k > 0) {
                            int slot = base + k;
                            for (int e = prob.foDeltaOffset[slot]; e < prob.foDeltaOffset[slot + 1]; ++e) {
                                int u = prob.foDeltaNode[e];
                                float dv = pk * static_cast<float>(prob.foDeltaVal[e]);
                                if (nThreads > 1 && M >= 256) locFo[u] += dv;
                                else expFo[u] += dv;
                            }
                        }
                    }
                }
            }
            if (nThreads > 1 && M >= 256) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for (int u = 0; u < nObjs; ++u) {
                    float s = expFo[u];
                    for (int th = 0; th < nThreads; ++th) s += tlExpFo[th][u];
                    expFo[u] = s;
                }
            }

            // 2. Levelized smooth forward
            for (int l = 1; l <= maxLv; ++l) {
                int sId = lvOff[l], cnt = lvOff[l + 1] - sId;
                if (cnt <= 0) continue;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(cnt >= 128)
#endif
                for (int idx = 0; idx < cnt; ++idx) {
                    int id = sId + idx;
                    int regIdx = prob.isRegionRoot[id];
                    float ld = ldSmooth(expFo[id]);
                    if (regIdx < 0) {
                        float a0, s0, a1, s1;
                        readLit(f0[id], a0, s0); readLit(f1[id], a1, s1);
                        float wa0, wa1, ws0, ws1;
                        float aIn = lse2W(a0, a1, gamma, wa0, wa1);
                        float sIn = lse2W(s0, s1, gammaS, ws0, ws1);
                        arr[id] = aIn + 1.0f + alpha * ld * (1.0f + beta * sIn);
                        slew[id] = ld; slewIn[id] = sIn;
                        fwdW[id * 4 + 0] = wa0; fwdW[id * 4 + 1] = wa1;
                        fwdW[id * 4 + 2] = ws0; fwdW[id * 4 + 3] = ws1;
                    } else {
                        int K = prob.candCount[regIdx], base = regIdx * maxK;
                        float mixA = 0.0f, mixS = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            int slot = base + k;
                            float pk = probArr[slot];
                            int wl = prob.candWireLit[slot];
                            float ca, cs, crSIn = 0.0f;
                            if (wl >= 0) {
                                readLit(wl, ca, cs);
                            } else {
                                int nG = prob.candNumGates[slot];
                                float locA[kGradMaxSubGates], locS[kGradMaxSubGates];
                                for (int g = 0; g < nG; ++g) {
                                    const SubGate & sg = prob.candSubGates[slot * kGradMaxSubGates + g];
                                    float a0, s0, a1, s1;
                                    if (sg.src0 >= 0) readLit(sg.src0, a0, s0); else { int p = -1 - sg.src0; a0 = locA[p]; s0 = locS[p]; }
                                    if (sg.src1 >= 0) readLit(sg.src1, a1, s1); else { int p = -1 - sg.src1; a1 = locA[p]; s1 = locS[p]; }
                                    float wa0, wa1, ws0, ws1;
                                    float aIn = lse2W(a0, a1, gamma, wa0, wa1);
                                    float sIn = lse2W(s0, s1, gammaS, ws0, ws1);
                                    candFwdW[(slot * kGradMaxSubGates + g) * 2 + 0] = wa0;
                                    candFwdW[(slot * kGradMaxSubGates + g) * 2 + 1] = ws0;
                                    float gLd = (g == nG - 1) ? ld : sg.load;
                                    locA[g] = aIn + 1.0f + alpha * gLd * (1.0f + beta * sIn);
                                    locS[g] = gLd;
                                    if (g == nG - 1) crSIn = sIn;
                                }
                                ca = locA[nG - 1]; cs = locS[nG - 1];
                            }
                            candArr[slot] = ca; candOutSlew[slot] = cs; candRootInSlew[slot] = crSIn;
                            mixA += pk * ca; mixS += pk * cs;
                        }
                        arr[id] = mixA; slew[id] = mixS; slewIn[id] = 0.0f;
                    }
                }
            }

            // 3. PO loss + PO grad
            float maxPo = -1e30f;
            for (int i = 0; i < nPOs; ++i) {
                float a, s; readLit(outs[i], a, s);
                poArr[i] = a; if (a > maxPo) maxPo = a;
            }
            if (t == 1) {
                int nc = 0;
                for (int i = 0; i < nPOs; ++i) if (poArr[i] >= tTarget - gamma) nc++;
                poNorm = static_cast<float>(std::max(1, nc));
            }
            double sumExp = 0.0, tnsSum = 0.0;
            for (int i = 0; i < nPOs; ++i) {
                sumExp += std::exp(static_cast<double>(poArr[i] - maxPo) / gamma);
                tnsSum += spF(poArr[i] - tTarget, gamma);
            }
            double wns = static_cast<double>(maxPo) + gamma * std::log(sumExp);
            double loss = (t2 * wns + t1 * (tnsSum / poNorm)) / depth0;
            if (t == 1) stats.initLoss = loss;
            if (t == T) stats.finalLoss = loss;

            std::fill(gArr.begin(), gArr.end(), 0.0f);
            std::fill(gSlew.begin(), gSlew.end(), 0.0f);
            std::fill(gPiNegArr.begin(), gPiNegArr.end(), 0.0f);
            std::fill(gPiNegSlew.begin(), gPiNegSlew.end(), 0.0f);
            for (int i = 0; i < nPOs; ++i) {
                float wWns = static_cast<float>(std::exp(static_cast<double>(poArr[i] - maxPo) / gamma) / sumExp);
                float wTns = sigF(poArr[i] - tTarget, gamma) / poNorm;
                float dLda = (t2 * wWns + t1 * wTns) / depth0;
                int u = outs[i] >> 1;
                if (u > nPIs) gArr[u] += dLda;
                else if (u >= 1 && piPhaseAware && (outs[i] & 1)) gPiNegArr[u] += dLda;
            }

            // 4. Reverse levelized Path 1 backward
            for (int l = maxLv; l >= 1; --l) {
                int sId = lvOff[l], cnt = lvOff[l + 1] - sId;
                if (cnt <= 0) continue;
                bool usePar = (nThreads > 1 && cnt >= 256);
                if (usePar) {
                    for (int th = 0; th < nThreads; ++th) {
                        std::fill(tlGArr[th].begin(), tlGArr[th].end(), 0.0f);
                        std::fill(tlGSlew[th].begin(), tlGSlew[th].end(), 0.0f);
                        std::fill(tlGPiA[th].begin(), tlGPiA[th].end(), 0.0f);
                        std::fill(tlGPiS[th].begin(), tlGPiS[th].end(), 0.0f);
                    }
                }
#ifdef _OPENMP
#pragma omp parallel if(usePar)
#endif
                {
                    int tid = 0;
#ifdef _OPENMP
                    tid = omp_get_thread_num();
#endif
                    auto & dstGA = usePar ? tlGArr[tid] : gArr;
                    auto & dstGS = usePar ? tlGSlew[tid] : gSlew;
                    auto & dstPA = usePar ? tlGPiA[tid] : gPiNegArr;
                    auto & dstPS = usePar ? tlGPiS[tid] : gPiNegSlew;
                    auto addG = [&](int lit, float da, float ds) {
                        int u = lit >> 1;
                        if (u == 0) return;
                        if (u <= nPIs) {
                            if (piPhaseAware && (lit & 1)) { dstPA[u] += da; dstPS[u] += ds; }
                        } else { dstGA[u] += da; dstGS[u] += ds; }
                    };
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (int idx = 0; idx < cnt; ++idx) {
                        int id = sId + idx;
                        float ga = gArr[id], gs = gSlew[id];
                        if (ga == 0.0f && gs == 0.0f) continue;
                        int regIdx = prob.isRegionRoot[id];
                        float ld = ldSmooth(expFo[id]);
                        if (regIdx < 0) {
                            float wa0 = fwdW[id * 4 + 0], wa1 = fwdW[id * 4 + 1];
                            float ws0 = fwdW[id * 4 + 2], ws1 = fwdW[id * 4 + 3];
                            float cS = ga * alpha * beta * ld;
                            addG(f0[id], ga * wa0, cS * ws0);
                            addG(f1[id], ga * wa1, cS * ws1);
                        } else {
                            int K = prob.candCount[regIdx], base = regIdx * maxK;
                            for (int k = 0; k < K; ++k) {
                                int slot = base + k;
                                float pk = probArr[slot];
                                if (pk == 0.0f) continue;
                                int wl = prob.candWireLit[slot];
                                if (wl >= 0) {
                                    addG(wl, ga * pk, gs * pk);
                                } else {
                                    int nG = prob.candNumGates[slot];
                                    float daL[kGradMaxSubGates], dsL[kGradMaxSubGates];
                                    for (int g = 0; g < nG; ++g) { daL[g] = 0.0f; dsL[g] = 0.0f; }
                                    daL[nG - 1] = ga * pk;
                                    for (int g = nG - 1; g >= 0; --g) {
                                        float dgA = daL[g];
                                        if (dgA == 0.0f) continue;
                                        const SubGate & sg = prob.candSubGates[slot * kGradMaxSubGates + g];
                                        float wa0 = candFwdW[(slot * kGradMaxSubGates + g) * 2 + 0];
                                        float ws0 = candFwdW[(slot * kGradMaxSubGates + g) * 2 + 1];
                                        float gLd = (g == nG - 1) ? ld : sg.load;
                                        float cS = dgA * alpha * beta * gLd;
                                        if (sg.src0 >= 0) addG(sg.src0, dgA * wa0, cS * ws0);
                                        else { int p = -1 - sg.src0; daL[p] += dgA * wa0; dsL[p] += cS * ws0; }
                                        if (sg.src1 >= 0) addG(sg.src1, dgA * (1.0f - wa0), cS * (1.0f - ws0));
                                        else { int p = -1 - sg.src1; daL[p] += dgA * (1.0f - wa0); dsL[p] += cS * (1.0f - ws0); }
                                    }
                                }
                            }
                        }
                    }
                }
                if (usePar) {
                    int prevMax = lvOff[l];
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                    for (int u = 1; u < prevMax; ++u) {
                        float sa = gArr[u], ss = gSlew[u];
                        for (int th = 0; th < nThreads; ++th) { sa += tlGArr[th][u]; ss += tlGSlew[th][u]; }
                        gArr[u] = sa; gSlew[u] = ss;
                    }
                    for (int u = 1; u <= nPIs; ++u) {
                        for (int th = 0; th < nThreads; ++th) {
                            gPiNegArr[u] += tlGPiA[th][u];
                            gPiNegSlew[u] += tlGPiS[th][u];
                        }
                    }
                }
            }

            // 5. Path 2 fanout gradient
            if (params.noFoGrad) {
                std::fill(gFo.begin(), gFo.end(), 0.0f);
            } else {
                const float invV0 = 1.0f / static_cast<float>(nNodes);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(nObjs >= 256)
#endif
                for (int u = 1; u < nObjs; ++u) {
                    float ef = expFo[u];
                    float sig = ldDeriv(ef);
                    float bU = std::max(static_cast<float>(prob.foBase[u]), foIncTh);
                    float reg = (foIncLam > 0.0f) ? (foIncLam * invV0 * sigF(ef - bU, tauFo)) : 0.0f;
                    if (u <= nPIs) {
                        gFo[u] = piPhaseAware ? (sig * (gPiNegArr[u] * piAlpha + gPiNegSlew[u]) + reg) : 0.0f;
                    } else {
                        int regIdx = prob.isRegionRoot[u];
                        if (regIdx < 0) {
                            gFo[u] = sig * (gArr[u] * alpha * (1.0f + beta * slewIn[u]) + gSlew[u]) + reg;
                        } else {
                            int K = prob.candCount[regIdx], base = regIdx * maxK;
                            float sumW = 0.0f;
                            for (int k = 0; k < K; ++k) {
                                int slot = base + k;
                                if (prob.candWireLit[slot] < 0) {
                                    sumW += probArr[slot] * (gArr[u] * alpha * (1.0f + beta * candRootInSlew[slot]) + gSlew[u]);
                                }
                            }
                            gFo[u] = sig * sumW + reg;
                        }
                    }
                }
            }

            // 6. Region grad + clipped Adam
            const float invV0 = 1.0f / static_cast<float>(nNodes);
            const float b1 = 0.9f, b2 = 0.999f, epsA = 1e-8f;
            const float bc1 = 1.0f - std::pow(b1, static_cast<float>(t));
            const float bc2 = 1.0f - std::pow(b2, static_cast<float>(t));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(M >= 256)
#endif
            for (int m = 0; m < M; ++m) {
                int r = prob.regionRoot[m], K = prob.candCount[m], base = m * maxK;
                float gaR = gArr[r], gsR = gSlew[r];
                float gp[kGradMaxK];
                float dotPG = 0.0f;
                for (int k = 0; k < K; ++k) {
                    int slot = base + k;
                    float g = gaR * candArr[slot] + gsR * candOutSlew[slot];
                    if (k > 0) {
                        for (int e = prob.foDeltaOffset[slot]; e < prob.foDeltaOffset[slot + 1]; ++e) {
                            g += gFo[prob.foDeltaNode[e]] * static_cast<float>(prob.foDeltaVal[e]);
                        }
                        g += lamArea * invV0 * prob.candDeltaArea[slot];
                    }
                    g -= 2.0f * discLam * invV0 * probArr[slot];
                    gp[k] = g;
                    dotPG += probArr[slot] * g;
                }
                for (int k = 0; k < K; ++k) {
                    int slot = base + k;
                    float gz = (probArr[slot] / tauP) * (gp[k] - dotPG);
                    gLogits[slot] = gz;
                    float mv = b1 * adamM[slot] + (1.0f - b1) * gz;
                    float vv = b2 * adamV[slot] + (1.0f - b2) * gz * gz;
                    adamM[slot] = mv; adamV[slot] = vv;
                    float upd = lr * (mv / bc1) / (std::sqrt(vv / bc2) + epsA);
                    if (upd > stepClip) upd = stepClip;
                    if (upd < -stepClip) upd = -stepClip;
                    logits[slot] -= upd;
                }
            }
            if (params.cpuGpuParity && t == 1) {
                stats.step0Grad = gLogits;
            }
        }
    }

    // Final probabilities
    double sumMaxP = 0.0;
    for (int m = 0; m < M; ++m) {
        int K = prob.candCount[m], base = m * maxK;
        float mx = logits[base];
        for (int k = 1; k < K; ++k) if (logits[base + k] > mx) mx = logits[base + k];
        float sumE = 0.0f;
        for (int k = 0; k < K; ++k) { probArr[base + k] = std::exp((logits[base + k] - mx) / lastTauP); sumE += probArr[base + k]; }
        float mp = 0.0f;
        for (int k = 0; k < K; ++k) { probArr[base + k] /= sumE; if (probArr[base + k] > mp) mp = probArr[base + k]; }
        sumMaxP += mp;
    }
    stats.avgMaxProb = static_cast<float>(sumMaxP / static_cast<double>(M));
    if (params.cpuGpuParity) stats.finalProb = probArr;

    auto tLoop1 = std::chrono::steady_clock::now();
    stats.msGradLoop = std::chrono::duration<double, std::milli>(tLoop1 - tLoop0).count();

    // Multi-threshold discrete search on CPU
    std::vector<float> thetas;
    if (!params.menuGreedy) {
        std::stringstream ss(params.gradThetas);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) {
                try { float v = std::stof(tok); if (std::isfinite(v)) thetas.push_back(v); } catch (...) {}
            }
        }
        if (thetas.empty()) thetas = {0.35f, 0.50f, 0.65f, 0.75f, 0.85f, 0.92f, 0.96f, 0.985f};
    }

    auto readLitHard = [&](int lit, float & aOut, float & sOut) {
        int u = lit >> 1;
        if (u == 0) { aOut = 0.0f; sOut = 0.0f; return; }
        if (u <= nPIs) {
            if (piPhaseAware && (lit & 1)) { float ld = ldHard(expFo[u]); aOut = piAlpha * ld; sOut = ld; }
            else { aOut = 0.0f; sOut = 0.0f; }
            return;
        }
        aOut = arr[u]; sOut = slew[u];
    };
    auto evalHardCPU = [&](const std::vector<int> & choices, int & outDa) -> float {
        int hDa = 0;
        for (int u = 0; u < nObjs; ++u) expFo[u] = static_cast<float>(prob.foBase[u]);
        for (int m = 0; m < M; ++m) {
            int ck = choices[m];
            if (ck > 0) {
                int slot = m * maxK + ck;
                hDa += prob.candDeltaAnd[slot];
                for (int e = prob.foDeltaOffset[slot]; e < prob.foDeltaOffset[slot + 1]; ++e) {
                    expFo[prob.foDeltaNode[e]] += static_cast<float>(prob.foDeltaVal[e]);
                }
            }
        }
        for (int l = 1; l <= maxLv; ++l) {
            int sId = lvOff[l], cnt = lvOff[l + 1] - sId;
            if (cnt <= 0) continue;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(cnt >= 256)
#endif
            for (int idx = 0; idx < cnt; ++idx) {
                int id = sId + idx;
                int regIdx = prob.isRegionRoot[id];
                float ld = ldHard(expFo[id]);
                if (regIdx < 0) {
                    float a0, s0, a1, s1;
                    readLitHard(f0[id], a0, s0); readLitHard(f1[id], a1, s1);
                    float sIn = s0 >= s1 ? s0 : s1;
                    arr[id] = (a0 >= a1 ? a0 : a1) + 1.0f + alpha * ld * (1.0f + beta * sIn);
                    slew[id] = ld;
                } else {
                    int slot = regIdx * maxK + choices[regIdx];
                    int wl = prob.candWireLit[slot];
                    if (wl >= 0) { readLitHard(wl, arr[id], slew[id]); }
                    else {
                        int nG = prob.candNumGates[slot];
                        float locA[kGradMaxSubGates], locS[kGradMaxSubGates];
                        for (int g = 0; g < nG; ++g) {
                            const SubGate & sg = prob.candSubGates[slot * kGradMaxSubGates + g];
                            float a0, s0, a1, s1;
                            if (sg.src0 >= 0) readLitHard(sg.src0, a0, s0); else { int p = -1 - sg.src0; a0 = locA[p]; s0 = locS[p]; }
                            if (sg.src1 >= 0) readLitHard(sg.src1, a1, s1); else { int p = -1 - sg.src1; a1 = locA[p]; s1 = locS[p]; }
                            float sIn = s0 >= s1 ? s0 : s1;
                            float gLd = (g == nG - 1) ? ld : sg.load;
                            locA[g] = (a0 >= a1 ? a0 : a1) + 1.0f + alpha * gLd * (1.0f + beta * sIn);
                            locS[g] = gLd;
                        }
                        arr[id] = locA[nG - 1]; slew[id] = locS[nG - 1];
                    }
                }
            }
        }
        float dHard = 0.0f;
        for (int i = 0; i < nPOs; ++i) {
            float a, s; readLitHard(outs[i], a, s);
            if (i == 0 || a > dHard) dHard = a;
        }
        outDa = hDa;
        return dHard;
    };

    std::vector<int> tmpChoices(M, 0);
    auto keepProp = [&](float th, float dPre, float dPost, int da, int raw, int rej) {
        if (raw == rej || !std::isfinite(dPost) || dPost > depth0 + 1e-3f) return;
        float sc = discreteScore(dPost, depth0, da, nNodes, wTotal);
        if (!std::isfinite(sc) || sc >= -1e-7f) return;
        for (const auto & p0 : stats.proposals) if (p0.choices == tmpChoices) return;
        auto pos = std::find_if(stats.proposals.begin(), stats.proposals.end(),
                                [&](const DiscProposal & p0) { return sc < p0.score - 1e-7f; });
        if (pos == stats.proposals.end() && static_cast<int>(stats.proposals.size()) >= params.rebuildTopK) return;
        stats.proposals.insert(pos, {tmpChoices, sc, th, dPre, dPost, raw, rej});
        if (static_cast<int>(stats.proposals.size()) > params.rebuildTopK) stats.proposals.pop_back();
    };

    for (float th : thetas) {
        int rawCnt = 0;
        for (int m = 0; m < M; ++m) {
            int K = prob.candCount[m], base = m * maxK;
            int bestK = 0; float bestP = th;
            for (int k = 1; k < K; ++k) if (probArr[base + k] >= bestP) { bestP = probArr[base + k]; bestK = k; }
            tmpChoices[m] = bestK;
            if (bestK > 0) rawCnt++;
        }
        if (rawCnt == 0) continue;
        int daPre = 0; float dPre = evalHardCPU(tmpChoices, daPre);
        int rejCnt = 0, hDa = daPre; float dPost = dPre;
        if (guardFn) { rejCnt = guardFn(tmpChoices, probArr); if (rejCnt > 0) dPost = evalHardCPU(tmpChoices, hDa); }
        keepProp(th, dPre, dPost, hDa, rawCnt, rejCnt);
    }

    auto tLoop2 = std::chrono::steady_clock::now();
    stats.msDiscSearch = std::chrono::duration<double, std::milli>(tLoop2 - tLoop1).count();
    return stats;
}

} // namespace rw4b
