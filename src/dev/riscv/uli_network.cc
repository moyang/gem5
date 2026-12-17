/*
 * Cycle-Accurate Inter-Processor User-Level Interrupt (ULI) Mesh Network
 * and Per-Core ULI Hardware Unit for Direct Task Stealing (DTS).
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
      ADD_STAT(reqBytes, "Total ULI request traffic in bytes (8B single-word)"),
      ADD_STAT(respBytes, "Total ULI response traffic in bytes (8B single-word)")
{}

UliNetwork::UliNetwork(const Params &p)
    : ClockedObject(p),
      numRows(p.num_rows),
      numCols(p.num_cols),
      channelLatency(p.channel_latency),
      routerLatency(p.router_latency),
      cpus(p.cpus),
      routerIds(p.router_ids),
      units(p.cpus.size()),
      linkFreeCycle(std::max<size_t>(p.cpus.size(),
                    static_cast<size_t>(p.num_rows * p.num_cols)) * 8,
                    Cycles(0)),
      stats(this)
{
    for (int id : p.big_core_ids) {
        bigCoreIds.insert(id);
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

    // Injection router latency
    t += routerLatency;

    // XY routing: X (columns) first, then Y (rows)
    while (c != dst_c) {
        int dir = (dst_c > c) ? 0 : 1; // 0=East, 1=West
        int node = r * numCols + c;
        Cycles &free_at = linkBusyUntil(node, dir, vc);
        Cycles depart = std::max(t, free_at);
        free_at = depart + Cycles(1);
        t = depart + channelLatency + routerLatency;
        stats.linkBusyCycles++;
        hops++;
        c += (dst_c > c) ? 1 : -1;
    }

    while (r != dst_r) {
        int dir = (dst_r > r) ? 2 : 3; // 2=South, 3=North
        int node = r * numCols + c;
        Cycles &free_at = linkBusyUntil(node, dir, vc);
        Cycles depart = std::max(t, free_at);
        free_at = depart + Cycles(1);
        t = depart + channelLatency + routerLatency;
        stats.linkBusyCycles++;
        hops++;
        r += (dst_r > r) ? 1 : -1;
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
    int dst_core = static_cast<int>(val & 0xFFFFULL);
    uint64_t payload = (val >> 16);

    if (src_core < 0 || src_core >= static_cast<int>(units.size())) {
        return;
    }

    auto &su = units[src_core];
    su.respBufValid = false;
    su.pendingReqSentCycle = curCycle();
    su.waitingForResp = true;

    stats.reqsSent++;
    stats.reqBytes += 8;

    // Self-steal or out-of-range target returns immediate NACK
    if (dst_core < 0 || dst_core >= static_cast<int>(units.size()) ||
        dst_core == src_core) {
        stats.respsNack++;
        stats.respBytes += 8;
        schedule(new EventFunctionWrapper(
            [this, src_core, dst_core]() {
                deliverResp(dst_core, src_core, 1 /* NACK */, 0);
            }, "UliSelfNack", true),
            clockEdge(Cycles(1)));
        return;
    }

    int hops = 0;
    Cycles lat = routeMessage(src_core, dst_core, 0 /* VC0 = req */, hops);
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
    if (tc && tc->status() == ThreadContext::Active && !du.reqBufValid &&
        !du.inHandler) {
        STATUS status = tc->readMiscRegNoEffect(MISCREG_STATUS);
        uint64_t ie = tc->readMiscReg(MISCREG_IE);
        Addr utvec = tc->readMiscRegNoEffect(MISCREG_UTVEC);
        if (status.uie && (ie & (1ULL << INT_SOFTWARE_USER)) && utvec != 0) {
            can_accept = true;
        }
    }

    if (!can_accept) {
        stats.respsNack++;
        stats.respBytes += 8;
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

    cpu->postInterrupt(0, INT_SOFTWARE_USER, 0);
}

void
UliNetwork::sendResp(int src_core, uint64_t val)
{
    int dst_core = static_cast<int>(val & 0xFFFFULL);
    uint64_t payload = (val >> 16);

    if (dst_core < 0 || dst_core >= static_cast<int>(units.size())) {
        return;
    }

    stats.respsAck++;
    stats.respBytes += 8;
    int hops = 0;
    Cycles lat = routeMessage(src_core, dst_core, 1 /* VC1 = resp */, hops);
    schedule(new EventFunctionWrapper(
        [this, src_core, dst_core, payload]() {
            deliverResp(src_core, dst_core, 0 /* ACK */, payload);
        }, "UliDeliverAck", true),
        clockEdge(lat));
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
