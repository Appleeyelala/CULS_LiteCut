#pragma once

#include <string>
#include <vector>
#include <ctime>
#include "algorithms/rewrite.h"

class AIGMan {
public:
    AIGMan(int mainManager = 1);
    ~AIGMan();

    // commands
    int readFile(const char * path);
    void saveFile(const char * path);
    void printTime();
    void printStats();

    void testCommand(int mode);

    // algorithms
    void strash(bool fCPU = false, bool fRecordTime = true);
    void balance(int sortDecId = 1, bool updateLevel = false);
    void rewrite(bool fUseZeros = false, bool fGPUDeduplicate = false);
    void rw4b(int rounds = 3, float fanoutAlpha = 0.20f, float piFanoutAlpha = 0.10f,
              float slewBeta = 0.005f, float lamArea = 0.05f, int macroMode = 0,
              bool noBudget = false, bool legacyV1 = false, int foCap = 0,
              bool adpScore = true, float adpW = 2.0f, float slackKappa = 2.0f,
              bool jointGrad = false, int gradSteps = 25, bool gradCheck = false,
              float tnsRho = 0.85f, float discLam = 0.30f, float gradLr = 0.20f,
              float foIncLam = 0.0f, float foIncTh = 6.0f, bool noFoGrad = false, bool deterministic = false,
              float gradLamArea = 2.0f, float gradZ0 = 2.5f, float gradTauPFinal = 0.45f,
              float gradStepClip = 0.35f, float gradTauFo = 0.1f,
              const std::string & gradThetas = "0.35,0.50,0.65,0.75,0.85,0.92,0.96,0.985",
              const std::string & gradOptim = "adam", bool stageAFallback = false, bool menuGreedy = false,
              int rebuildTopK = 1, bool gradTrace = false,
              const std::string & rebuildTopKMode = "fallback",
              float foDriveKnee = 4.0f, float foLowWeight = 0.25f,
              bool techAreaCal = false, float etaCut = 0.25f);
    void refactor(bool fAlgMFFC = false, bool fUseZeros = false, int cutSize = 12);
    void resub(bool fUseZeros = false, bool fUseConstr = true, bool fUpdateLevel = false, int cutSize = 8, int addNodes = 1);

    // memory helpers
    void allocHost();
    void allocDevice();
    void toHost();
    void toDevice();
    void clearHost();
    void clearDevice();

    // other helpers
    void resetTime();
    void setAigCreated(int aigCreated);
    void setPrevCmdRewrite(int prevCmdRewrite);
    AIGMan * getAuxAig(const std::string & name);
    void addAuxAig(AIGMan * pManAux);
    void setAlgTime(clock_t startTime, bool updateTotal = false);
    void setFullTime(clock_t startTime, bool updateTotal = false);
    void updateLevel(int * pLevel, int * pFanin0, int * pFanin1, int nObjs, int nPIs);

    // debug uses
    void show();
    void showDevice();

    // host data
    int nObjs;   // 1 (const 1) + nPIs + nNodes (actually POs are a subset of nodes)
    int nPIs;
    int nPOs;
    int nNodes;
    int nLevels; // records the delay of the AIG after executing each command
    int * pFanin0, * pFanin1; // saves 2 * id + 0/1
    int * pOuts;              // saves 2 * id + 0/1
    int * pNumFanouts;
    int * pLevel;  // not in use for now

    std::string moduleName; // name of the circuit module
    std::string modulePath; // the external file path
    std::string moduleInfo; // comments and additional info in the last part of the file
    int deviceAllocated; // indicator of whether device data is allocated

    // device data
    int * d_pnObjs;
    int * d_pnPIs;
    int * d_pnPOs;
    int * d_pnNodes;
    int * d_pFanin0, * d_pFanin1;
    int * d_pOuts;
    int * d_pNumFanouts;
    int * d_pLevel;  // not in use for now

    // auxiliary aig managers used in certain algorithms
    // note, auxiliary aigs should be allocated by algorithms but deallocated by this main manager
    std::vector<AIGMan *> vManAux;
    int verbose;

private:
    int readFromMemory(char * pContents, int nFileSize);

    void resetRewriteManager();
    void updateFromRewriteManager(int deduplicateMode = 0);

    int mainManager; // indicator of whether this is the main manager of gpuls
    int aigCreated = 0; // indicator of whether the AIG is created or null

    // time recordings
    clock_t prevAlgTime = 0;
    clock_t totalAlgTime = 0;
    clock_t prevFullTime = 0;
    clock_t totalFullTime = 0;

    // rewrite dedicated data
    int prevCmdRewrite = 0;
    rw::CPUSolver rwMan;

};
