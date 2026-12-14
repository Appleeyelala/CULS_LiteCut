#include <cmath>
#include <stdexcept>
#include <iostream>
#include <sstream>
#include <string>
#include "CLI11.hpp"
#include "command_manager.h"
#include "algorithms/rw4b.h"
#include "misc/string_utils.h"
#include "algorithms/gate3a.h"
#include "algorithms/gate3c.h"
#include "algorithms/gate3d.h"
#include "algorithms/gate3e.h"

using strUtil::descWithDefault;

int parseCmd(CLI::App & parser, const std::vector<std::string> & vLiterals){
    std::string cmd = "";
    for (int i = 0; i < vLiterals.size(); i++) {
        cmd += vLiterals[i];
        if (i != vLiterals.size() - 1)
            cmd += " ";
    }

    try {
        parser.parse(cmd, true);
    } catch (const CLI::CallForHelp &e) {
        std::cout << parser.help();
        return 0;
    } catch (const CLI::ParseError &e) {
        return 1;
    }
    return 2;
}

// *************** command handler implementations ***************

int readHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    if (vLiterals.size() < 2)
        return 1;
    aigman.readFile(vLiterals[1].c_str());
    return 0;
}

int writeHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    if (vLiterals.size() < 2)
        return 1;

    if (!strUtil::endsWith(vLiterals[1], ".aig")) {
        printf("write: only support .aig format!\n");
        return 1;
    }
    aigman.saveFile(vLiterals[1].c_str());
    return 0;
}

int timeHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    aigman.printTime();
    return 0;
}

int printStatsHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    aigman.printStats();
    return 0;
}

int balanceHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    bool fSort = false;
    CLI::App parser("Perform Balance");
    parser.add_flag("-s", fSort, descWithDefault("using id when sorting", fSort));
    parser.add_option("-v", aigman.verbose, descWithDefault("verbose level", aigman.verbose));

    int ret;
    if((ret = parseCmd(parser, vLiterals)) < 2 )
        return ret;

    int sortDecId = 1;
    if(fSort){
        sortDecId = 0;
        printf("** balance without using id as tie break when sorting.\n");
    }

    aigman.balance(sortDecId, true); // strash to update level if balance is called manually
    return 0;
}

int rewriteHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    bool fUseZeros = false, fGPUDeduplicate = true;

    CLI::App parser("Perform rewrite");
    parser.add_flag("-z", fUseZeros, descWithDefault("using zero", fUseZeros));
    parser.add_flag("-d", fGPUDeduplicate, descWithDefault("using GPU deduplicate", fGPUDeduplicate));
    parser.add_option("-v", aigman.verbose, descWithDefault("verbose level", aigman.verbose));

    int ret;
    if((ret = parseCmd(parser, vLiterals)) < 2 )
        return ret;

    aigman.rewrite(fUseZeros, fGPUDeduplicate);
    return 0;
}

int rw4bHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    int rounds = 3;
    float fanoutAlpha = 0.20f;
    float piFanoutAlpha = 0.10f;
    float slewBeta = 0.005f;
    float lamArea = 0.05f;
    bool condBalance = false;
    bool structMacro = false;
    bool noBudget = false;
    bool legacyV1 = false;
    bool noAdp = false;
    float adpW = 2.0f;
    float slackKappa = 2.0f;
    int foCap = 0;
    bool jointGrad = false;
    int gradSteps = 25;
    bool gradCheck = false;
    float tnsRho = 0.85f;
    float discLam = 0.30f;
    float gradLr = 0.20f;
    float foIncLam = 0.0f;
    float foIncTh = 6.0f;
    bool noFoGrad = false;
    bool deterministic = false;
    float gradLamArea = 1.0f;
    float gradZ0 = 2.5f;
    float gradTauPFinal = 0.45f;
    float gradStepClip = 0.35f;
    float gradTauFo = 0.1f;
    std::string gradThetas = "0.35,0.50,0.65,0.75,0.85,0.92,0.96,0.985";
    std::string gradOptim = "adam";
    bool stageAFallback = false;
    bool menuGreedy = false;
    int rebuildTopK = 3;
    std::string rebuildTopKMode = "fallback";
    float foDriveKnee = 4.0f;
    float foLowWeight = 0.25f;
    bool techAreaCal = false;
    float etaCut = 0.25f;
    bool gradTrace = false;
    float maxCumAreaInc = 0.0f;
    bool gradHighThetaBackup = false;
    bool outerDualSlope = false;
    bool fixWarmBest = false;
    bool offCritAreaPass = false;
    bool flowPreBal = false;
    bool flowPostRfz = false;
    bool cpuGrad = false;
    int maxCands = 4;
    std::string diagDumpDir = "";
    bool gpuProfile = false;
    bool cpuGpuParity = false;

    CLI::App parser("Perform GPU fanout-aware global sensitivity 4B rewrite");
    parser.add_option("-r", rounds, descWithDefault("number of rounds", rounds));
    parser.add_option("-a", fanoutAlpha, descWithDefault("AND fanout alpha", fanoutAlpha));
    parser.add_option("-p", piFanoutAlpha, descWithDefault("PI fanout alpha", piFanoutAlpha));
    parser.add_option("-s", slewBeta, descWithDefault("slew coupling beta", slewBeta));
    parser.add_option("-l", lamArea, descWithDefault("area penalty lambda (legacy mode)", lamArea));
    parser.add_option("--fo-cap", foCap, descWithDefault("fanout-capped strash limit (0=unlimited)", foCap));
    parser.add_option("--adp-w", adpW, descWithDefault("ADP delay weight w in w*dD/D - da/A", adpW));
    parser.add_option("--kappa", slackKappa, descWithDefault("near-critical slack gate kappa*tau", slackKappa));
    parser.add_flag("--no-adp", noAdp, descWithDefault("disable ADP scoring and use legacy lamArea", noAdp));
    parser.add_flag("--joint-grad", jointGrad, descWithDefault("Stage B: GPU multi-region joint gradient optimization", jointGrad));
    parser.add_option("--steps", gradSteps, descWithDefault("Stage B: inner joint gradient steps per round", gradSteps));
    parser.add_flag("--grad-check", gradCheck, descWithDefault("Stage B: run finite-difference gradient verification", gradCheck));
    parser.add_option("--tns-rho", tnsRho, descWithDefault("Stage B: TNS target ratio rho * D0", tnsRho));
    parser.add_option("--disc-lam", discLam, descWithDefault("Stage B: final Gini discretization magnet weight", discLam));
    parser.add_option("--lr", gradLr, descWithDefault("Stage B: Adam learning rate for logits", gradLr));
    parser.add_option("--fo-inc-lam", foIncLam, descWithDefault("Stage B: bounded linear net-fanout-increase penalty weight", foIncLam));
    parser.add_option("--fo-inc-th", foIncTh, descWithDefault("Stage B: free fanout ceiling threshold F_th", foIncTh));
    parser.add_flag("--no-fo-grad", noFoGrad, descWithDefault("Stage B ablation: disable Path 2 fanout adjoint gradient (g_fo=0)", noFoGrad));
    parser.add_flag("--deterministic", deterministic, descWithDefault("Stage B: deterministic reductions for bit-exact reproducibility", deterministic));
    parser.add_option("--grad-lam-area", gradLamArea, descWithDefault("Stage B: area loss weight", gradLamArea));
    parser.add_option("--z0", gradZ0, descWithDefault("Stage B: warm-start no-op logit z_{m,0}", gradZ0));
    parser.add_option("--tau-p-final", gradTauPFinal, descWithDefault("Stage B: final softmax temperature tauP", gradTauPFinal));
    parser.add_option("--step-clip", gradStepClip, descWithDefault("Stage B: per-step logit update clip", gradStepClip));
    parser.add_option("--tau-fo", gradTauFo, descWithDefault("Stage B: SoftPlus fanout smoothing tau_fo", gradTauFo));
    parser.add_option("--thetas", gradThetas, "Stage B: comma-separated discrete line search thresholds [default = 0.35,...,0.985]");
    parser.add_option("--optim", gradOptim, "Stage B: optimizer (adam or sgd) [default = adam]");
    parser.add_flag("--stage-a-fallback", stageAFallback, descWithDefault("Stage B: include guarded Stage A greedy candidate in discrete line search", stageAFallback));
    parser.add_flag("--menu-greedy", menuGreedy, descWithDefault("Stage B attribution: fixed Stage B menu + guard, greedy local ADP choice (no gradient)", menuGreedy));
    parser.add_option("--rebuild-top-k", rebuildTopK, "Stage B: distinct discrete proposals to rebuild and rerank (1 keeps the original policy)")
        ->check(CLI::Range(1, 9));
    parser.add_option("--rebuild-top-k-mode", rebuildTopKMode, "Stage B: rebuild top-k mode (fallback or rerank) [default = fallback]")
        ->check(CLI::IsMember({"fallback", "rerank"}));
    parser.add_option("--fo-drive-knee", foDriveKnee, descWithDefault("Stage B: Path 2 dual-slope drive knee F_drive", foDriveKnee));
    parser.add_option("--fo-low-weight", foLowWeight, descWithDefault("Stage B: Path 2 low-fanout slope weight w_low", foLowWeight));
    parser.add_flag("--tech-area-cal", techAreaCal, descWithDefault("Stage B: offline ASAP7 4-cut NPN template area calibration", techAreaCal));
    parser.add_option("--eta-cut", etaCut, descWithDefault("Stage B: cut-leaf expansion penalty eta_cut", etaCut));
    parser.add_flag("--grad-trace", gradTrace, "Stage B: report fixed-objective metrics during gradient optimization");
    parser.add_option("--max-cum-area-inc", maxCumAreaInc, descWithDefault("Stage B v5 A1: cumulative AND cap relative to entry N0 (0=off)", maxCumAreaInc));
    parser.add_flag("--grad-high-theta-backup", gradHighThetaBackup, descWithDefault("Stage B v5 A2: independent pure-gradient high-theta backup queue", gradHighThetaBackup));
    parser.add_flag("--outer-dual-slope", outerDualSlope, descWithDefault("Stage B v5 A3: unify outer forward/menu/guard with dual-slope load", outerDualSlope));
    parser.add_flag("--fix-warm-best", fixWarmBest, descWithDefault("Stage B v5 A3-wb: re-select warm-best after wire-fold pruning", fixWarmBest));
    parser.add_flag("--off-crit-area-pass", offCritAreaPass, descWithDefault("Stage B v5 A4: 1-pass off-critical 4-cut area recovery", offCritAreaPass));
    parser.add_flag("--flow-pre-bal", flowPreBal, descWithDefault("Stage B v5 Flow: guarded pure-GPU balance before rw4b", flowPreBal));
    parser.add_flag("--flow-post-rfz", flowPostRfz, descWithDefault("Stage B v5 Flow: guarded pure-GPU refactor -m -z after rw4b", flowPostRfz));
    parser.add_flag("--cpu-grad", cpuGrad, descWithDefault("Stage B v5 Phase 3: same-algorithm OpenMP CPU joint-grad solver", cpuGrad));
    parser.add_option("--max-cands", maxCands, descWithDefault("Stage B v6 Diag 3: per-region candidate menu cap (4..16)", maxCands));
    parser.add_option("--diag-dump-dir", diagDumpDir, descWithDefault("Stage B v6 Diag 1+2: dump Round-1 proposals & AIGs to directory", diagDumpDir));
    parser.add_flag("--gpu-profile", gpuProfile, descWithDefault("Stage B v6 Diag 4: print detailed GPU alloc/H2D/kernel/D2H/mem stats", gpuProfile));
    parser.add_flag("--cpu-gpu-parity", cpuGpuParity, descWithDefault("Stage B v6 Diag 4: compare CPU vs GPU grad/prob/loss on Round-1 snapshot", cpuGpuParity));
    parser.add_flag("-b", condBalance, descWithDefault("conditional v3-gated GPU balance", condBalance));
    parser.add_flag("-m", structMacro, descWithDefault("v3-gated GPU struct macro {orig,bal,rfz,bal_rfz}", structMacro));
    parser.add_flag("--no-budget", noBudget, descWithDefault("disable slack_other hard fanout budget guard", noBudget));
    parser.add_flag("--v1", legacyV1, descWithDefault("exact CPU 4B_fo020_ann_i3 parity mode", legacyV1));
    parser.add_option("-v", aigman.verbose, descWithDefault("verbose level", aigman.verbose));

    int ret;
    if ((ret = parseCmd(parser, vLiterals)) < 2)
        return ret;

    if (!std::isfinite(gradTauFo) || gradTauFo <= 0.0f ||
        !std::isfinite(gradTauPFinal) || gradTauPFinal <= 0.0f ||
        !std::isfinite(gradLr) || gradLr < 0.0f ||
        !std::isfinite(gradStepClip) || gradStepClip <= 0.0f ||
        !std::isfinite(gradLamArea) || !std::isfinite(gradZ0) ||
        !std::isfinite(foDriveKnee) || foDriveKnee < 1.0f ||
        !std::isfinite(foLowWeight) || foLowWeight < 0.0f || foLowWeight > 1.0f ||
        !std::isfinite(etaCut) || etaCut < 0.0f ||
        !std::isfinite(maxCumAreaInc) || maxCumAreaInc < 0.0f ||
        maxCands < 4 || maxCands > 16 ||
        !std::isfinite(fanoutAlpha) || !std::isfinite(piFanoutAlpha) || !std::isfinite(slewBeta)) {
        fprintf(stderr, "rw4b: invalid non-finite or out-of-range numerical parameter\n");
        return 1;
    }

    int macroMode = structMacro ? 2 : (condBalance ? 1 : 0);
    rw4b::Rw4BParams p;
    p.rounds = rounds;
    p.fanoutAlpha = fanoutAlpha;
    p.piFanoutAlpha = piFanoutAlpha;
    p.slewBeta = slewBeta;
    p.lamArea = lamArea;
    p.macroMode = macroMode;
    p.foCap = foCap;
    p.adpScore = !noAdp;
    p.adpW = adpW;
    p.slackKappa = slackKappa;
    p.jointGrad = jointGrad;
    p.gradSteps = gradSteps;
    p.gradCheck = gradCheck;
    p.tnsRho = tnsRho;
    p.discLam = discLam;
    p.gradLr = gradLr;
    p.foIncLam = foIncLam;
    p.foIncTh = foIncTh;
    p.noFoGrad = noFoGrad;
    p.deterministic = deterministic;
    p.gradLamArea = gradLamArea;
    p.gradZ0 = gradZ0;
    p.gradTauPFinal = gradTauPFinal;
    p.gradStepClip = gradStepClip;
    p.gradTauFo = gradTauFo;
    p.gradThetas = gradThetas;
    p.gradOptim = gradOptim;
    p.stageAFallback = stageAFallback;
    p.menuGreedy = menuGreedy;
    p.rebuildTopK = rebuildTopK;
    p.gradTrace = gradTrace;
    p.rebuildTopKMode = rebuildTopKMode;
    p.foDriveKnee = foDriveKnee;
    p.foLowWeight = foLowWeight;
    p.techAreaCal = techAreaCal;
    p.etaCut = etaCut;
    p.maxCumAreaInc = maxCumAreaInc;
    p.gradHighThetaBackup = gradHighThetaBackup;
    p.outerDualSlope = outerDualSlope;
    p.fixWarmBest = fixWarmBest;
    p.offCritAreaPass = offCritAreaPass;
    p.flowPreBal = flowPreBal;
    p.flowPostRfz = flowPostRfz;
    p.cpuGrad = cpuGrad;
    p.maxCands = maxCands;
    p.diagDumpDir = diagDumpDir;
    p.gpuProfile = gpuProfile;
    p.cpuGpuParity = cpuGpuParity;
    p.verbose = aigman.verbose;
    if (legacyV1) {
        p.piPhaseAware = false;
        p.piFanoutAlpha = 0.0f;
        p.slewBeta = 0.0f;
        p.strashAware = false;
        p.fanoutBudget = false;
        p.perRootK = 1;
        p.adpScore = false;
    } else if (noBudget) {
        p.fanoutBudget = false;
    }
    if (aigman.nNodes > 0) {
        rw4b::runRw4B(aigman, p);
    }
    return 0;
}

int refactorHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    bool fUseZeros = false, fAlgMFFC = true;
    int cutSize = 12;

    CLI::App parser("Perform refactor");
    parser.add_flag("-z", fUseZeros, descWithDefault("fUseZeros", fUseZeros));
    parser.add_flag("-m", fAlgMFFC, descWithDefault("fAlgMFFC (deprecated, always true)", fAlgMFFC));
    parser.add_option("-K", cutSize, descWithDefault("cut size (<=15)", cutSize));
    parser.add_option("-v", aigman.verbose, descWithDefault("verbose level", aigman.verbose));

    int ret;
    if((ret = parseCmd(parser, vLiterals)) < 2 )
        return ret;

    aigman.refactor(fAlgMFFC, fUseZeros, cutSize);
    return 0;
}

int gate3aMFFCPartitionDumpHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    std::string outputDir;
    int cutSize = 12;

    CLI::App parser("Gate 3A read-only CULS MFFC/FFC partition dump");
    parser.add_option("-o,--output", outputDir, "directory for the audit dump")->required();
    parser.add_option("-K", cutSize, descWithDefault("maximum cut size (<=15)", cutSize));

    int ret;
    if ((ret = parseCmd(parser, vLiterals)) < 2)
        return ret;
    if (aigman.nObjs == 0 || aigman.modulePath.empty()) {
        printf("gate3a: read an AIG before running the audit.\n");
        return 1;
    }

    // This handler calls only the discovery front half.  It intentionally
    // does not call AIGMan::refactor() or any replacement path.
    return gate3aMFFCDump(
        outputDir.c_str(), aigman.modulePath.c_str(),
        aigman.nObjs, aigman.nPIs, aigman.nPOs, aigman.nNodes,
        aigman.pFanin0, aigman.pFanin1, aigman.pOuts,
        aigman.pNumFanouts, cutSize, aigman.verbose
    );
}

int gate3cRewriteDecisionDumpHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    std::string outputDir;

    CLI::App parser("Gate 3C read-only GPU rewrite decision dump");
    parser.add_option("-o,--output", outputDir, "directory for the raw decision dump")->required();

    int ret;
    if ((ret = parseCmd(parser, vLiterals)) < 2)
        return ret;
    if (aigman.nObjs == 0 || aigman.modulePath.empty()) {
        printf("gate3c: read an AIG before running the audit.\n");
        return 1;
    }

    return gate3cRewriteDecisionDump(
        outputDir.c_str(), aigman.modulePath.c_str(),
        aigman.nObjs, aigman.nPIs, aigman.nPOs, aigman.nNodes,
        aigman.pFanin0, aigman.pFanin1, aigman.pOuts,
        aigman.pNumFanouts
    );
}

int gate3dRewriteExecutionAuditHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    std::string outputDir;
    std::string regionMap;

    CLI::App parser("Gate 3D GPU rewrite execution audit");
    parser.add_option("-o,--output", outputDir, "directory for the execution audit")->required();
    parser.add_option("--region-map", regionMap, "Gate 3A node_to_strict_mffc_region.csv")->required();

    int ret = parseCmd(parser, vLiterals);
    if (ret < 2)
        return ret;
    if (aigman.nObjs == 0 || aigman.modulePath.empty()) {
        printf("gate3d: read an AIG before running the audit.\n");
        return 1;
    }

    return gate3dRewriteExecutionAudit(
        outputDir.c_str(), aigman.modulePath.c_str(), regionMap.c_str(),
        aigman.nObjs, aigman.nPIs, aigman.nPOs, aigman.nNodes,
        aigman.pFanin0, aigman.pFanin1, aigman.pOuts,
        aigman.pNumFanouts
    );
}

int gate3eExecutionReplayHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    std::string outputDir;
    std::string regionMap;
    std::string configPath;

    CLI::App parser("Gate 3E execution-aware candidate replay");
    parser.add_option("-o,--output", outputDir, "replay output directory")->required();
    parser.add_option("--region-map", regionMap, "Gate 3A node_to_strict_mffc_region.csv")->required();
    parser.add_option("--config", configPath, "ordered replay configuration file")->required();

    int ret = parseCmd(parser, vLiterals);
    if (ret < 2)
        return ret;
    if (aigman.nObjs == 0 || aigman.modulePath.empty()) {
        printf("gate3e: read an AIG before running the replay.\n");
        return 1;
    }

    return gate3eExecutionReplay(
        outputDir.c_str(), aigman.modulePath.c_str(), regionMap.c_str(), configPath.c_str(),
        aigman.nObjs, aigman.nPIs, aigman.nPOs, aigman.nNodes,
        aigman.pFanin0, aigman.pFanin1, aigman.pOuts, aigman.pNumFanouts
    );
}

int strashHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    bool fCPU = false;

    CLI::App parser("Perform Structural Hash");
    parser.add_flag("-c", fCPU, descWithDefault("fCPU", fCPU));
    parser.add_option("-v", aigman.verbose, descWithDefault("verbose level", aigman.verbose));

    int ret;
    if((ret = parseCmd(parser, vLiterals)) < 2 )
        return ret;

    aigman.strash(fCPU, true);
    return 0;
}

int resyn2Handler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    // command:
    // b; rw -d; rf -m; st; b; rw -d; rw -z -d; rw -z -d; b -s; rf -m -z; st; 
    // rw -z -d; rw -z -d; b -s

    int cutSize = 12;

    CLI::App parser("Perform resyn2");
    parser.add_option("-K", cutSize, 
                      descWithDefault("maximum cut size used in refactoring", cutSize));
    parser.add_option("-v", aigman.verbose, descWithDefault("verbose level", aigman.verbose));
    
    int ret;
    if((ret = parseCmd(parser, vLiterals)) < 2 )
        return ret;

    if (aigman.nNodes == 0)
        return 0;

clock_t startTime = clock();

    aigman.balance(1);
    aigman.rewrite(false, true);
    aigman.refactor(true, false, cutSize);
    aigman.strash(false, true);
    aigman.balance(1);
    aigman.rewrite(false, true);
    aigman.rewrite(true, true);
    aigman.rewrite(true, true);
    aigman.balance(0);
    aigman.refactor(true, true, cutSize);
    aigman.strash(false, true);
    aigman.rewrite(true, true);
    aigman.rewrite(true, true);
    aigman.balance(0);
    aigman.strash(false, true);

aigman.setAlgTime(startTime);
aigman.setFullTime(startTime);

    return 0;
}

int resubHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    int cutSize = 8,  addNodes = 1, verbose=1;
    bool fUseZeros = false, fUseConstr = true, fUpdateLevel = false;

    CLI::App parser("Perform recorded library based optimization");
    parser.add_flag("-z", fUseZeros, descWithDefault("fUseZeros", fUseZeros));
    parser.add_flag("-l", fUpdateLevel, descWithDefault("fUpdateLevel", fUpdateLevel));
    parser.add_option("-k", cutSize, descWithDefault("cut size (<=15)", cutSize));
    parser.add_option("-n", addNodes, descWithDefault("max number of nodes to add (0 <= num <=3 )", addNodes));
    parser.add_option("-v", aigman.verbose, descWithDefault("verbose level", aigman.verbose));

    int ret;
    if((ret = parseCmd(parser, vLiterals)) < 2 )
        return ret;

    assert(cutSize>0);  assert(cutSize<=15);
    assert(addNodes>=0);    assert(addNodes<=3);

    aigman.resub(fUseZeros, fUseConstr, fUpdateLevel, cutSize, addNodes);
    return 0;
}

int resyn2rsHandler(AIGMan & aigman, const std::vector<std::string> & vLiterals) {
    // command:
    // b; st; rs -k 6; rw -d; rs -k 6 -n 2; st; rf -m -K 10; st;
    // rs -k 8; b; st; rs -k 8 -n 2; rw -d;
    // rs -k 10; rw -z -d; rs -k 10 -n 2; b; st;
    // rs -k 10; st; rf -m -z -K 10; st; rs -k 10 -n 2; rw -d -z; b; st;

    int cutSize = 12;
    CLI::App parser("Perform resyn2rs");
    parser.add_option("-K", cutSize, 
                      descWithDefault("maximum cut size used in refactoring", cutSize));
    parser.add_option("-v", aigman.verbose, descWithDefault("verbose level", aigman.verbose));
    
    int ret;
    if((ret = parseCmd(parser, vLiterals)) < 2 )
        return ret;

    if (aigman.nNodes == 0)
        return 0;

clock_t startTime = clock();

    aigman.balance(1);
    aigman.strash(false, true);
    aigman.resub(false, true, false, 6, 1);
    aigman.rewrite(false, true);
    aigman.resub(false, true, false, 6, 2);
    aigman.strash(false, true);
    aigman.refactor(true, false, cutSize);
    aigman.strash(false, true);

    aigman.resub(false, true, false, 8, 1);
    aigman.balance(1);
    aigman.strash(false, true);
    aigman.resub(false, true, false, 8, 2);
    aigman.rewrite(false, true);

    aigman.resub(false, true, false, 10, 1);
    aigman.rewrite(true, true);
    aigman.resub(false, true, false, 10, 2);
    aigman.balance(1);
    aigman.strash(false, true);

    aigman.resub(false, true, false, 10, 1);
    aigman.strash(false, true);
    aigman.refactor(true, true, cutSize);
    aigman.strash(false, true);
    aigman.resub(false, true, false, 10, 2);
    aigman.rewrite(true, true);
    aigman.balance(1);
    aigman.strash(false, true);

aigman.setAlgTime(startTime);
aigman.setFullTime(startTime);

    return 0;
}

// add an register entry here when add a new command
void CmdMan::registerAllCommands() {
    // basic commands
    registerCommand("read", readHandler);
    registerCommand("write", writeHandler);
    registerCommand("time", timeHandler);
    registerCommand("ps", printStatsHandler);
    registerCommand("print_stats", printStatsHandler);

    // main algorithms
    registerCommand("b", balanceHandler);
    registerCommand("balance", balanceHandler);
    registerCommand("rw", rewriteHandler);
    registerCommand("rewrite", rewriteHandler);
    registerCommand("rw4b", rw4bHandler);
    registerCommand("rf", refactorHandler);
    registerCommand("refactor", refactorHandler);
    registerCommand("gate3a_mffc_partition_dump", gate3aMFFCPartitionDumpHandler);
    registerCommand("gate3c_rewrite_decisions_dump", gate3cRewriteDecisionDumpHandler);
    registerCommand("gate3d_rewrite_execution_audit", gate3dRewriteExecutionAuditHandler);
    registerCommand("gate3e_execution_replay", gate3eExecutionReplayHandler);
    registerCommand("rs", resubHandler);
    registerCommand("resub", resubHandler);
    registerCommand("st", strashHandler);
    registerCommand("strash", strashHandler);

    registerCommand("resyn2", resyn2Handler);
    registerCommand("resyn2rs", resyn2rsHandler);
    registerCommand("r2rs", resyn2rsHandler);
}

void CmdMan::registerCommand(const std::string & cmd, const CommandHandler & cmdHandlerFunc) {
    if (htCmdFuncs.find(cmd) != htCmdFuncs.end()) {
        printf("Command %s already added!\n", cmd.c_str());
        return;
    }

    htCmdFuncs[cmd] = cmdHandlerFunc;
}

void CmdMan::launchCommand(AIGMan & aigman, const std::string & cmd, const std::vector<std::string> & vLiterals) {
    if (vLiterals.size() == 0 || vLiterals[0] != cmd) {
        printf("Wrong argument format of command %s!\n", cmd.c_str());
        return;
    }

    auto cmdRet = htCmdFuncs.find(cmd);
    if (cmdRet == htCmdFuncs.end()) {
        printf("Command %s not registered, ignored.\n", cmd.c_str());
        return;
    }

    auto & cmdHandler = cmdRet->second;
    int ret = cmdHandler(aigman, vLiterals);
    if (ret == 1) {
        printf("Command %s not recognized or in wrong format!\n", cmd.c_str());
        return;
    }
}

void CmdMan::cliMenuAddCommands(AIGMan & aigman, std::unique_ptr<cli::Menu> & cliMenu) {
    for (const auto & it : htCmdFuncs) {
        const auto & cmd = it.first;

        auto cliFunc = [&](std::ostream& out, std::vector<std::string> vTokens) {
            // vTokens provided by cli does not include cmd as the first element, add a new one
            std::vector<std::string> vLiterals;
            vLiterals.push_back(cmd);
            vLiterals.insert(vLiterals.end(), vTokens.begin(), vTokens.end());

            launchCommand(aigman, cmd, vLiterals);
        };

        cliMenu->Insert(cmd, cliFunc, cmd);
    }
}
