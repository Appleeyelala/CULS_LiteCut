#pragma once

#include <string>

class AIGMan;

namespace rw4b {

struct Rw4BParams {
    int rounds = 3;
    float fanoutAlpha = 0.20f;
    float piFanoutAlpha = 0.10f;
    float slewBeta = 0.005f;
    float lamArea = 0.05f;
    float fanoutReg = 0.0005f;
    int fanoutPivot = 6;
    float minTau = 1.0f;
    float maxTau = 6.0f;
    float spreadCoeff = 0.2f;
    bool piPhaseAware = true;
    bool strashAware = true;
    bool fanoutBudget = true;
    int perRootK = 2;
    float budgetTol = 1e-4f;
    int foCap = 0;          // Fanout-capped strash limit (0 = unlimited / no duplicate gates)
    bool adpScore = true;   // P0-3: scale-invariant ADP first-order scoring w*(dD/D) - da/A
    float adpW = 2.0f;      // P0-3: delay weight w in ADP score
    float slackKappa = 2.0f;// P0-2/P0-3: near-critical gate slack(root) <= kappa * tau
    int macroMode = 0; // 0: pure rw4b, 1: v3-gated GPU balance (-b), 2: v3-gated GPU struct {orig,bal,rfz,bal_rfz} (-m)
    // Stage B: GPU multi-region end-to-end differentiable joint gradient optimization
    bool jointGrad = false;
    int gradSteps = 25;
    bool gradCheck = false;
    float tnsRho = 0.85f;
    float discLam = 0.30f;
    float gradLr = 0.20f;
    float foIncLam = 0.0f;  // Stage B: optional bounded linear net-fanout-increase penalty weight
    float foIncTh = 6.0f;   // Stage B: free fanout ceiling B(u) = max(fo_base(u), foIncTh)
    bool noFoGrad = false;  // Stage B ablation: zero out Path 2 fanout-coupled adjoint gradient (g_fo = 0)
    bool deterministic = false; // Phase 0: deterministic host-ordered reductions (bit-exact reproducible)
    // Phase 3 (P1-C1/C3): explicit CLI parameterization for Stage B constants
    float gradLamArea = 1.0f;   // Stage B area term weight (v4 default: 1.0; 2.0 for tight-area Pareto)
    float gradZ0 = 2.5f;        // Stage B warm-start no-op logit z_{m,0}
    float gradTauPFinal = 0.45f;// Stage B final softmax temperature tauP
    float gradStepClip = 0.35f; // Stage B per-step logit update clip
    float gradTauFo = 0.1f;     // Stage B SoftPlus fanout smoothing tau_fo
    std::string gradThetas = "0.35,0.50,0.65,0.75,0.85,0.92,0.96,0.985";
    std::string gradOptim = "adam"; // "adam" or "sgd" (global-norm-scaled SGD)
    bool stageAFallback = false;    // Phase 5 (P0-D): add guarded Stage A greedy candidate to discrete line search
    bool menuGreedy = false;        // P1-3 attribution: fixed Stage B menu + guard, greedy local ADP choice (no gradient)
    int rebuildTopK = 3;
    std::string rebuildTopKMode = "fallback"; // "fallback" (only try rank 2..K if rank 1 fails/worse than noop) or "rerank"
    float foDriveKnee = 4.0f;       // Stage B v4 Path 2 dual-slope drive knee F_drive
    float foLowWeight = 0.25f;      // Stage B v4 Path 2 low-fanout slope weight w_low (1.0 = legacy single-slope)
    bool techAreaCal = false;       // Stage B v4 Step 2: offline ASAP7 4-cut NPN template area calibration
    float etaCut = 0.25f;           // Stage B v4 Step 2: cut-leaf expansion penalty eta_cut
    bool gradTrace = false;
    // Stage B v5 modular toggles (all default-OFF to preserve exact v4 baseline)
    float maxCumAreaInc = 0.0f;     // A1: >0 enforces N_new <= floor((1 + maxCumAreaInc) * N_entry)
    bool gradHighThetaBackup = false; // A2: independent pure-gradient high-theta backup queue
    bool outerDualSlope = false;    // A3-load: unify outer forward/menu/guard with dual-slope load
    bool fixWarmBest = false;       // A3-wb: re-select best remaining positive cand when wire-fold warm-best is pruned
    bool offCritAreaPass = false;   // A4: 1-pass off-critical 4-cut area recovery after timing rounds
    bool flowPreBal = false;        // Phase 2: guarded pure-GPU balance before rw4b
    bool flowPostRfz = false;       // Phase 2: guarded pure-GPU refactor -m -z after rw4b
    bool cpuGrad = false;           // Phase 3: same-algorithm OpenMP CPU joint-grad solver
    // Stage B v6 Phase 0 diagnostics (all default-OFF; maxCands=4 preserves exact v5 behavior)
    int maxCands = 4;               // Diag 3: per-region candidate menu cap (4..16, default 4)
    std::string diagDumpDir = "";   // Diag 1+2: dump Round-1 proposals + metadata JSONL to dir
    bool gpuProfile = false;        // Diag 4: print detailed GPU alloc/H2D/kernel/D2H/mem stats
    bool cpuGpuParity = false;      // Diag 4: compare CPU & GPU grad/prob/loss on Round-1 snapshot
    int verbose = 1;
};

void runRw4B(AIGMan & aigman, const Rw4BParams & params);

} // namespace rw4b
