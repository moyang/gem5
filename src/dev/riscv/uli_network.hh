/*
 * Cycle-Accurate Inter-Processor User-Level Interrupt (ULI) Mesh Network
 * and Per-Core Virtualized ULI Hardware Unit (vUITT / AIA / UINTR-class)
 * for Direct Task Stealing (DTS / vDTS) on Monolithic and Multi-Chiplet UCIe
 * big.TINY Systems.
 */

#ifndef __DEV_RISCV_ULI_NETWORK_HH__
#define __DEV_RISCV_ULI_NETWORK_HH__

#include <cstdint>
#include <unordered_set>
#include <vector>

#include "base/statistics.hh"
#include "cpu/base.hh"
#include "params/UliNetwork.hh"
#include "sim/clocked_object.hh"

namespace gem5
{

namespace RiscvISA
{

class UliNetwork : public ClockedObject
{
  public:
    PARAMS(UliNetwork);

    UliNetwork(const Params &p);
    ~UliNetwork() override;

    void init() override;

    static UliNetwork *instance() { return _instance; }

    // Called from RISC-V custom ULI CSR reads/writes
    void sendReq(int src_core, uint64_t val);
    uint64_t recvResp(int core_id);
    uint64_t recvReq(int core_id);
    void sendResp(int src_core, uint64_t val);

    // Called from RiscvFault::invoke and uret for latency/overhead profiling
    void notifyInterruptTaken(int core_id);
    void notifyHandlerExit(int core_id);
    // Called when ustatus.uie transitions to 0: NACK any unaccepted pending req
    void notifyUieDisabled(int core_id);
    int getVirtualWorkerId(int core_id) const;

    int numCores() const { return cpus.size(); }

  private:
    static UliNetwork *_instance;

    struct VuittEntry
    {
        bool valid = true;
        uint16_t asid = 1;
        int physCore = 0;
        Cycles preemptUntil = Cycles(0);
    };

    struct CoreUliUnit
    {
        uint16_t asid = 1;
        int virtualWorkerId = 0;

        bool reqBufValid = false;
        uint32_t reqBufSrc = 0;
        uint64_t reqBufPayload = 0;
        Tick reqArrivedTick = 0;

        // Hardware-latched requester capability (prevents forged uli.send_resp targets!)
        bool pendingRespValid = false;
        int pendingRespDst = -1;
        uint16_t pendingRespAsid = 0;

        bool respBufValid = false;
        uint32_t respBufStatus = 0; // 0 = ACK, 1 = NACK
        uint32_t respBufSrc = 0;
        uint64_t respBufPayload = 0;

        Cycles pendingReqSentCycle = Cycles(0);
        bool waitingForResp = false;

        bool inHandler = false;
        Tick handlerEnterTick = 0;

        // Per-core LRU vUITT$ tag list (front = MRU, back = LRU)
        std::vector<int> vuittLru;
    };

    int numRows;
    int numCols;
    Cycles channelLatency;
    Cycles routerLatency;

    // 2027 Multi-Chiplet UCIe & Virtualization parameters
    int chipletRows;
    int chipletCols;
    Cycles ucieLatency;
    Cycles vuliLookupLatency;
    Cycles sharedNocExtraCycles;
    Cycles preemptIntervalCycles;
    Cycles preemptDurationCycles;
    int vuittEntries;
    Cycles vuittMissLatency;
    size_t nextPreemptVictim = 0;

    std::vector<BaseCPU *> cpus;
    std::vector<int> routerIds;
    std::unordered_set<int> bigCoreIds;
    std::vector<CoreUliUnit> units;
    std::vector<VuittEntry> vuitt;

    // Per-link occupancy: [node][dir (0=E,1=W,2=S,3=N)][vc (0=req,1=resp)]
    std::vector<Cycles> linkFreeCycle;

    Cycles &linkBusyUntil(int node, int dir, int vc)
    {
        return linkFreeCycle[(node * 4 + dir) * 2 + vc];
    }

    Cycles routeMessage(int src, int dst, int vc, int &hops_out);
    void deliverReq(int src, int dst, uint64_t payload);
    void deliverResp(int src, int dst, uint32_t status, uint64_t payload);
    void triggerPeriodicPreemption();

    struct UliStats : public statistics::Group
    {
        UliStats(statistics::Group *parent);

        statistics::Scalar reqsSent;
        statistics::Scalar respsAck;
        statistics::Scalar respsNack;
        statistics::Scalar totalHops;
        statistics::Scalar totalNetLatencyCycles;
        statistics::Scalar totalRoundTripCycles;
        statistics::Scalar roundTripsCompleted;
        statistics::Scalar linkBusyCycles;
        statistics::Scalar tinyInterruptCount;
        statistics::Scalar tinyInterruptLatencyCycles;
        statistics::Scalar bigInterruptCount;
        statistics::Scalar bigInterruptLatencyCycles;
        statistics::Scalar totalHandlerCycles;
        statistics::Scalar handlersCompleted;
        statistics::Scalar reqBytes;
        statistics::Scalar respBytes;
        // 2027 vUITT$ & D2D counters
        statistics::Scalar vUittHits;
        statistics::Scalar vUittCacheHits;
        statistics::Scalar vUittCacheMisses;
        statistics::Scalar vUittPreemptNacks;
        statistics::Scalar vUittAsidNacks;
        statistics::Scalar ucieCrossings;
    } stats;
};

} // namespace RiscvISA
} // namespace gem5

#endif // __DEV_RISCV_ULI_NETWORK_HH__
