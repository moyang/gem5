/*
 * Cycle-Accurate Inter-Processor User-Level Interrupt (ULI) Mesh Network
 * and Per-Core Virtualized ULI Hardware Unit (vUITT / AIA / UINTR-class)
 * for Direct Task Stealing (DTS / vDTS).
 */

#include "dev/riscv/uli_network.hh"

#include <algorithm>
#include <cstdlib>

#include "arch/riscv/fault_codes.hh"
#include "arch/riscv/isa.hh"
#include "arch/riscv/regs/misc.hh"
#include "base/logging.hh"
#include "cpu/thread_context.hh"
#include "sim/eventq.hh"

namespace gem5
{

namespace RiscvISA
{

UliNetwork *UliNetwork::_instance = nullptr;

UliNetwork::UliStats::UliStats(statistics::Group *parent)
    : statistics::Group(parent),
      ADD_STAT(reqsSent, "Total ULI request messages sent"),
      ADD_STAT(respsAck, "Total ULI ACK response messages sent"),
      ADD_STAT(respsNack, "Total ULI NACK response messages sent"),
      ADD_STAT(totalHops, "Total ULI mesh hops traversed (req + resp)"),
      ADD_STAT(totalNetLatencyCycles, "Total ULI one-way network latency (cycles)"),
      ADD_STAT(totalRoundTripCycles, "Total ULI steal round-trip latency (cycles)"),
      ADD_STAT(roundTripsCompleted, "Total ULI steal round-trips completed"),
      ADD_STAT(linkBusyCycles, "Total ULI link-cycles occupied"),
      ADD_STAT(tinyInterruptCount, "Number of ULIs taken on tiny cores"),
      ADD_STAT(tinyInterruptLatencyCycles, "Total ULI interrupt latency on tiny cores (cycles)"),
      ADD_STAT(bigInterruptCount, "Number of ULIs taken on big cores"),
      ADD_STAT(bigInterruptLatencyCycles, "Total ULI interrupt latency on big cores (cycles)"),
      ADD_STAT(totalHandlerCycles, "Total cycles spent inside ULI handlers"),
      ADD_STAT(handlersCompleted, "Total ULI handlers completed (uret)"),
      ADD_STAT(reqBytes, "Total ULI request traffic in bytes (16B single-flit)"),
      ADD_STAT(respBytes, "Total ULI response traffic in bytes (16B single-flit)"),
      ADD_STAT(vUittHits, "Total successful ASID-checked vUITT translations"),
      ADD_STAT(vUittCacheHits, "Per-core LRU vUITT$ hits"),
      ADD_STAT(vUittCacheMisses, "Per-core LRU vUITT$ misses (L2 refill)"),
      ADD_STAT(vUittPreemptNacks, "Total hardware NACKs due to OS-preempted vUITT entry"),
      ADD_STAT(vUittAsidNacks, "Total hardware NACKs due to ASID/capability mismatch"),
      ADD_STAT(ucieCrossings, "Total ULI messages traversing a UCIe die-to-die bridge")
{}

UliNetwork::UliNetwork(const Params &p)
    : ClockedObject(p),
      numRows(p.num_rows),
      numCols(p.num_cols),
      channelLatency(p.channel_latency),
      routerLatency(p.router_latency),
      chipletRows(std::max(1, p.chiplet_rows)),
      chipletCols(std::max(1, p.chiplet_cols)),
      ucieLatency(p.ucie_latency),
      vuliLookupLatency(p.vuli_lookup_latency),
      sharedNocExtraCycles(p.shared_noc_extra_cycles),
      preemptIntervalCycles(p.preempt_interval_cycles),
      preemptDurationCycles(p.preempt_duration_cycles),
      vuittEntries(std::max(0, p.vuitt_entries)),
      vuittMissLatency(p.vuitt_miss_latency),
      cpus(p.cpus),
      routerIds(p.router_ids),
      units(p.cpus.size()),
      vuitt(p.cpus.size()),
      linkFreeCycle(std::max<size_t>(p.cpus.size(),
                    static_cast<size_t>(p.num_rows * p.num_cols)) * 8,
                    Cycles(0)),
      stats(this)
{
    for (int id : p.big_core_ids) {
        bigCoreIds.insert(id);
    }
    for (size_t i = 0; i < vuitt.size(); ++i) {
        vuitt[i].valid = true;
        vuitt[i].asid = 1;
        vuitt[i].physCore = static_cast<int>(i);
        vuitt[i].preemptUntil = Cycles(0);
        units[i].virtualWorkerId = static_cast<int>(i);
    }
}

UliNetwork::~UliNetwork()
{
    if (_instance == this) {
        _instance = nullptr;
    }
}

void
UliNetwork::init()
{
    ClockedObject::init();
    _instance = this;

    if (preemptIntervalCycles > Cycles(0) && !vuitt.empty()) {
        schedule(new EventFunctionWrapper(
            [this]() { triggerPeriodicPreemption(); },
            "UliPeriodicPreempt", true),
            clockEdge(preemptIntervalCycles));
    }
}

void
UliNetwork::triggerPeriodicPreemption()
{
    if (vuitt.empty()) {
        return;
    }
    // Deterministically pick the next non-root worker to mark preempted in vUITT
    size_t n = vuitt.size();
    for (size_t tries = 0; tries < n; ++tries) {
        size_t cand = nextPreemptVictim % n;
        nextPreemptVictim = (nextPreemptVictim + 1) % n;
        if (cand != 0) {
            vuitt[cand].preemptUntil = curCycle() + preemptDurationCycles;
            break;
        }
    }
    schedule(new EventFunctionWrapper(
        [this]() { triggerPeriodicPreemption(); },
        "UliPeriodicPreempt", true),
        clockEdge(preemptIntervalCycles));
}

Cycles
UliNetwork::routeMessage(int src, int dst, int vc, int &hops_out)
{
    Cycles now = curCycle();
    Cycles t = now;
    int hops = 0;

    int src_rtr = (src < static_cast<int>(routerIds.size())) ? routerIds[src] : src;
    int dst_rtr = (dst < static_cast<int>(routerIds.size())) ? routerIds[dst] : dst;
    int r = src_rtr / numCols;
    int c = src_rtr % numCols;
    int dst_r = dst_rtr / numCols;
    int dst_c = dst_rtr % numCols;

    int chip_h = std::max(1, numRows / chipletRows);
    int chip_w = std::max(1, numCols / chipletCols);

    // Injection router latency
    t += routerLatency;

    // XY routing: X (columns) first, then Y (rows)
    while (c != dst_c) {
        int dir = (dst_c > c) ? 0 : 1; // 0=East, 1=West
        int next_c = c + ((dst_c > c) ? 1 : -1);
        int node = r * numCols + c;
        Cycles &free_at = linkBusyUntil(node, dir, vc);
        Cycles depart = std::max(t, free_at);
        free_at = depart + Cycles(1);
        Cycles extra = sharedNocExtraCycles;
        if (ucieLatency > Cycles(0) && (c / chip_w) != (next_c / chip_w)) {
            extra += ucieLatency;
            stats.ucieCrossings++;
        }
        t = depart + channelLatency + routerLatency + extra;
        stats.linkBusyCycles++;
        hops++;
        c = next_c;
    }

    while (r != dst_r) {
        int dir = (dst_r > r) ? 2 : 3; // 2=South, 3=North
        int next_r = r + ((dst_r > r) ? 1 : -1);
        int node = r * numCols + c;
        Cycles &free_at = linkBusyUntil(node, dir, vc);
        Cycles depart = std::max(t, free_at);
        free_at = depart + Cycles(1);
        Cycles extra = sharedNocExtraCycles;
        if (ucieLatency > Cycles(0) && (r / chip_h) != (next_r / chip_h)) {
            extra += ucieLatency;
            stats.ucieCrossings++;
        }
        t = depart + channelLatency + routerLatency + extra;
        stats.linkBusyCycles++;
        hops++;
        r = next_r;
    }

    // Ejection link latency
    t += channelLatency;
    hops_out = hops + 1;
    stats.totalHops += hops_out;
    Cycles net_lat = t - now;
    stats.totalNetLatencyCycles += net_lat;
    return net_lat;
}

void
UliNetwork::sendReq(int src_core, uint64_t val)
{
    int logical_dst = static_cast<int>(val & 0xFFFFULL);
    uint64_t payload = (val >> 16);

    if (src_core < 0 || src_core >= static_cast<int>(units.size())) {
        return;
    }

    auto &su = units[src_core];
    su.respBufValid = false;
    su.pendingReqSentCycle = curCycle();
    su.waitingForResp = true;

    stats.reqsSent++;
    stats.reqBytes += 16;

    // Self-steal or out-of-range logical target returns immediate NACK
    if (logical_dst < 0 || logical_dst >= static_cast<int>(vuitt.size()) ||
        logical_dst == src_core) {
        stats.respsNack++;
        stats.respBytes += 16;
        schedule(new EventFunctionWrapper(
            [this, src_core, logical_dst]() {
                deliverResp(logical_dst, src_core, 1 /* NACK */, 0);
            }, "UliSelfNack", true),
            clockEdge(Cycles(1)));
        return;
    }

    // Real per-core LRU vUITT$ lookup when vuittEntries > 0
    Cycles lookup_lat = vuliLookupLatency;
    if (vuittEntries > 0) {
        auto &lru = su.vuittLru;
        auto it = std::find(lru.begin(), lru.end(), logical_dst);
        if (it != lru.end()) {
            lru.erase(it);
            lru.insert(lru.begin(), logical_dst);
            stats.vUittCacheHits++;
            lookup_lat = vuliLookupLatency;
        } else {
            if (static_cast<int>(lru.size()) >= vuittEntries) {
                lru.pop_back();
            }
            lru.insert(lru.begin(), logical_dst);
            stats.vUittCacheMisses++;
            lookup_lat = vuittMissLatency;
        }
    }

    // 2027 Hardware vUITT translation & ASID/preemption capability check
    const auto &ve = vuitt[logical_dst];
    if (!ve.valid || ve.asid != su.asid) {
        stats.vUittAsidNacks++;
        stats.respsNack++;
        stats.respBytes += 16;
        Cycles nack_lat = std::max(Cycles(1), lookup_lat);
        schedule(new EventFunctionWrapper(
            [this, src_core, logical_dst]() {
                deliverResp(logical_dst, src_core, 1 /* NACK */, 0);
            }, "UliAsidNack", true),
            clockEdge(nack_lat));
        return;
    }

    if (curCycle() < ve.preemptUntil) {
        // Self-invalidate stale cached entry in thief's vUITT$
        auto &lru = su.vuittLru;
        auto it = std::find(lru.begin(), lru.end(), logical_dst);
        if (it != lru.end()) {
            lru.erase(it);
        }
        stats.vUittPreemptNacks++;
        stats.respsNack++;
        stats.respBytes += 16;
        Cycles nack_lat = std::max(Cycles(1), lookup_lat);
        schedule(new EventFunctionWrapper(
            [this, src_core, logical_dst]() {
                deliverResp(logical_dst, src_core, 1 /* NACK */, 0);
            }, "UliPreemptNack", true),
            clockEdge(nack_lat));
        return;
    }

    int dst_core = ve.physCore;
    stats.vUittHits++;

    int hops = 0;
    Cycles lat = routeMessage(src_core, dst_core, 0 /* VC0 = req */, hops) +
                 lookup_lat;
    schedule(new EventFunctionWrapper(
        [this, src_core, dst_core, payload]() {
            deliverReq(src_core, dst_core, payload);
        }, "UliDeliverReq", true),
        clockEdge(lat));
}

void
UliNetwork::deliverReq(int src, int dst, uint64_t payload)
{
    auto &du = units[dst];
    BaseCPU *cpu = cpus[dst];
    ThreadContext *tc = cpu ? cpu->getContext(0) : nullptr;

    bool can_accept = false;
    // Also re-check ASID and preemption status at delivery time (handles
    // in-flight race when OS preempts victim while steal packet is in NoC)
    bool preempted_in_flight =
        (dst >= 0 && dst < static_cast<int>(vuitt.size()) &&
         curCycle() < vuitt[dst].preemptUntil);
    if (preempted_in_flight) {
        stats.vUittPreemptNacks++;
        auto &lru = units[src].vuittLru;
        auto it = std::find(lru.begin(), lru.end(), dst);
        if (it != lru.end()) {
            lru.erase(it);
        }
    } else if (tc && tc->status() == ThreadContext::Active &&
               !du.reqBufValid && !du.inHandler && du.asid == units[src].asid) {
        STATUS status = tc->readMiscRegNoEffect(MISCREG_STATUS);
        uint64_t ie = tc->readMiscReg(MISCREG_IE);
        Addr utvec = tc->readMiscRegNoEffect(MISCREG_UTVEC);
        if (status.uie && (ie & (1ULL << INT_SOFTWARE_USER)) && utvec != 0) {
            can_accept = true;
        }
    }

    if (!can_accept) {
        stats.respsNack++;
        stats.respBytes += 16;
        int hops = 0;
        Cycles lat = routeMessage(dst, src, 1 /* VC1 = resp */, hops);
        schedule(new EventFunctionWrapper(
            [this, dst, src]() {
                deliverResp(dst, src, 1 /* NACK */, 0);
            }, "UliDeliverNack", true),
            clockEdge(lat));
        return;
    }

    du.reqBufValid = true;
    du.reqBufSrc = static_cast<uint32_t>(src);
    du.reqBufPayload = payload;
    du.reqArrivedTick = curTick();
    // Latch requester provenance in hardware so uli.send_resp cannot forge targets
    du.pendingRespValid = true;
    du.pendingRespDst = src;
    du.pendingRespAsid = units[src].asid;

    cpu->postInterrupt(0, INT_SOFTWARE_USER, 0);
}

void
UliNetwork::sendResp(int src_core, uint64_t val)
{
    uint64_t payload = (val >> 16);
    if (src_core < 0 || src_core >= static_cast<int>(units.size())) {
        return;
    }
    auto &su = units[src_core];
    // Enforce hardware-latched requester provenance (ignore forged software dst_core!)
    if (!su.pendingRespValid || su.pendingRespDst < 0 ||
        su.pendingRespDst >= static_cast<int>(units.size()) ||
        units[su.pendingRespDst].asid != su.pendingRespAsid) {
        return;
    }
    int dst_core = su.pendingRespDst;
    su.pendingRespValid = false;
    su.pendingRespDst = -1;

    stats.respsAck++;
    stats.respBytes += 16;
    int hops = 0;
    Cycles lat = routeMessage(src_core, dst_core, 1 /* VC1 = resp */, hops);
    schedule(new EventFunctionWrapper(
        [this, src_core, dst_core, payload]() {
            deliverResp(src_core, dst_core, 0 /* ACK */, payload);
        }, "UliDeliverAck", true),
        clockEdge(lat));
}

int
UliNetwork::getVirtualWorkerId(int core_id) const
{
    if (core_id >= 0 && core_id < static_cast<int>(units.size())) {
        return units[core_id].virtualWorkerId;
    }
    return core_id;
}

void
UliNetwork::deliverResp(int src, int dst, uint32_t status, uint64_t payload)
{
    auto &du = units[dst];
    du.respBufValid = true;
    du.respBufStatus = status;
    du.respBufSrc = static_cast<uint32_t>(src);
    du.respBufPayload = payload;
    if (du.waitingForResp) {
        du.waitingForResp = false;
        stats.totalRoundTripCycles += (curCycle() - du.pendingReqSentCycle);
        stats.roundTripsCompleted++;
    }
}

uint64_t
UliNetwork::recvResp(int core_id)
{
    if (core_id < 0 || core_id >= static_cast<int>(units.size())) {
        return 0;
    }
    auto &u = units[core_id];
    if (!u.respBufValid) {
        return 0;
    }
    uint64_t ret = 1ULL |
                   ((static_cast<uint64_t>(u.respBufStatus) & 0x3ULL) << 1) |
                   ((static_cast<uint64_t>(u.respBufSrc) & 0xFFFFULL) << 8) |
                   (u.respBufPayload << 24);
    u.respBufValid = false;
    return ret;
}

uint64_t
UliNetwork::recvReq(int core_id)
{
    if (core_id < 0 || core_id >= static_cast<int>(units.size())) {
        return 0;
    }
    auto &u = units[core_id];
    if (!u.reqBufValid) {
        return 0;
    }
    uint64_t ret = 1ULL |
                   ((static_cast<uint64_t>(u.reqBufSrc) & 0xFFFFULL) << 8) |
                   (u.reqBufPayload << 24);
    u.reqBufValid = false;
    if (cpus[core_id]) {
        cpus[core_id]->clearInterrupt(0, INT_SOFTWARE_USER, 0);
    }
    return ret;
}

void
UliNetwork::notifyInterruptTaken(int core_id)
{
    if (core_id < 0 || core_id >= static_cast<int>(units.size())) {
        return;
    }
    auto &u = units[core_id];
    u.inHandler = true;
    u.handlerEnterTick = curTick();
    if (u.reqArrivedTick > 0 && curTick() >= u.reqArrivedTick) {
        Cycles lat = ticksToCycles(curTick() - u.reqArrivedTick);
        if (bigCoreIds.count(core_id) > 0) {
            stats.bigInterruptCount++;
            stats.bigInterruptLatencyCycles += lat;
        } else {
            stats.tinyInterruptCount++;
            stats.tinyInterruptLatencyCycles += lat;
        }
    }
}

void
UliNetwork::notifyHandlerExit(int core_id)
{
    if (core_id < 0 || core_id >= static_cast<int>(units.size())) {
        return;
    }
    auto &u = units[core_id];
    if (u.inHandler) {
        u.inHandler = false;
        if (curTick() >= u.handlerEnterTick) {
            stats.totalHandlerCycles +=
                ticksToCycles(curTick() - u.handlerEnterTick);
        }
        stats.handlersCompleted++;
    }
}

void
UliNetwork::notifyUieDisabled(int core_id)
{
    if (core_id < 0 || core_id >= static_cast<int>(units.size())) {
        return;
    }
    auto &u = units[core_id];
    if (u.reqBufValid && !u.inHandler) {
        int src = static_cast<int>(u.reqBufSrc);
        u.reqBufValid = false;
        if (cpus[core_id]) {
            cpus[core_id]->clearInterrupt(0, INT_SOFTWARE_USER, 0);
        }
        stats.respsNack++;
        stats.respBytes += 8;
        int hops = 0;
        Cycles lat = routeMessage(core_id, src, 1 /* VC1 = resp */, hops);
        schedule(new EventFunctionWrapper(
            [this, core_id, src]() {
                deliverResp(core_id, src, 1 /* NACK */, 0);
            }, "UliDeliverDisableNack", true),
            clockEdge(lat));
    }
}

} // namespace RiscvISA
} // namespace gem5
