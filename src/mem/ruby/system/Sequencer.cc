/*
 * Copyright (c) 2019-2021,2023 ARM Limited
 * All rights reserved.
 *
 * The license below extends only to copyright in the software and shall
 * not be construed as granting a license to any other intellectual
 * property including but not limited to intellectual property relating
 * to a hardware implementation of the functionality of the software
 * licensed hereunder.  You may use the software subject to the license
 * terms below provided that you ensure that this notice is replicated
 * unmodified and in its entirety in all distributions of the software,
 * modified or unmodified, in source code or in binary form.
 *
 * Copyright (c) 1999-2008 Mark D. Hill and David A. Wood
 * Copyright (c) 2013 Advanced Micro Devices, Inc.
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are
 * met: redistributions of source code must retain the above copyright
 * notice, this list of conditions and the following disclaimer;
 * redistributions in binary form must reproduce the above copyright
 * notice, this list of conditions and the following disclaimer in the
 * documentation and/or other materials provided with the distribution;
 * neither the name of the copyright holders nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "mem/ruby/system/Sequencer.hh"

#include "base/logging.hh"
#include "base/str.hh"
#include "cpu/testers/rubytest/RubyTester.hh"
#include "debug/LLSC.hh"
#include "debug/ProtocolTrace.hh"
#include "debug/RubyHitMiss.hh"
#include "debug/RubySequencer.hh"
#include "debug/RubyStats.hh"
#include "mem/packet.hh"
#include "mem/ruby/profiler/Profiler.hh"
#include "mem/ruby/protocol/PrefetchBit.hh"
#include "mem/ruby/protocol/RubyAccessMode.hh"
#include "mem/ruby/slicc_interface/RubyRequest.hh"
#include "mem/ruby/slicc_interface/RubySlicc_Util.hh"
#include "mem/ruby/system/RubySystem.hh"

namespace gem5
{

namespace ruby
{

namespace
{
std::unordered_map<int, Sequencer*> s_hcc_sequencers;
} // anonymous namespace

Sequencer*
Sequencer::getHccSequencer(int cpu_id)
{
    auto it = s_hcc_sequencers.find(cpu_id);
    return (it != s_hcc_sequencers.end()) ? it->second : nullptr;
}

void
Sequencer::setHccEpochCsr(uint64_t val)
{
    uint8_t ep = static_cast<uint8_t>(val & 0xFu);
    // Never clamp 0/15 to core-private Epoch 1 under Sluice v2 (clamp to shared mutable Epoch 2).
    m_hcc_active_epoch = (ep == 0 || ep == 15) ? 2 : ep;
    uint32_t mask = static_cast<uint32_t>((val >> 16) & 0xFFFFu);
    m_hcc_epoch_mask = (mask == 0) ? 0xFFFEu : mask;
    m_hcc_read_slot = static_cast<unsigned>((val >> 32) & 0x7u);
}

uint64_t
Sequencer::getHccEpochCsr() const
{
    return (static_cast<uint64_t>(m_hcc_read_slot) << 32) |
           (static_cast<uint64_t>(m_hcc_epoch_mask) << 16) |
           static_cast<uint64_t>(m_hcc_active_epoch);
}

void
Sequencer::setHccPersistBase(uint64_t val)
{
    unsigned slot = static_cast<unsigned>(val & 0x7u);
    bool allow_write = ((val >> 3) & 0x1u) != 0;
    Addr base = static_cast<Addr>(val & ~0x3FULL);
    auto &r = m_hcc_persist_regions[slot];
    // Invalidate slot while updating base; setHccPersistLimit atomically activates (base, limit).
    r.valid = false;
    r.base = base;
    r.allow_write = allow_write;
}

void
Sequencer::setHccPersistLimit(uint64_t val)
{
    unsigned slot = static_cast<unsigned>(val & 0x7u);
    uint8_t target_epoch = static_cast<uint8_t>((val >> 3) & 0x7u);
    Addr limit = static_cast<Addr>(val & ~0x3FULL);
    auto &r = m_hcc_persist_regions[slot];
    r.limit = limit;
    r.target_epoch = target_epoch;
    if (target_epoch == 0) {
        r.allow_write = false;
    }
    r.valid = (limit > r.base);
}

uint64_t
Sequencer::getHccPersistBase() const
{
    const auto &r = m_hcc_persist_regions[m_hcc_read_slot];
    return (r.base & ~0x3FULL) | (r.allow_write ? 0x8ULL : 0ULL) |
           static_cast<uint64_t>(m_hcc_read_slot & 0x7u);
}

uint64_t
Sequencer::getHccPersistLimit() const
{
    const auto &r = m_hcc_persist_regions[m_hcc_read_slot];
    return (r.limit & ~0x3FULL) |
           (static_cast<uint64_t>(r.target_epoch & 0x7u) << 3) |
           static_cast<uint64_t>(m_hcc_read_slot & 0x7u);
}

bool
Sequencer::lookupHccRegion(Addr vaddr, bool is_store, uint8_t &out_epoch) const
{
    // Strict priority: any overlapping Epoch-0 (Shared-RO) slot ALWAYS dominates Epoch 1..7,
    // preventing an overlapping writable slot from bypassing Epoch-0 write protection.
    bool matched_rw = false;
    uint8_t rw_epoch = 0;
    for (unsigned i = 0; i < NUM_HCC_REGION_SLOTS; ++i) {
        const auto &r = m_hcc_persist_regions[i];
        if (r.valid && vaddr >= r.base && vaddr < r.limit) {
            if (r.target_epoch == 0) {
                if (is_store) {
                    return false; // Epoch-0 RO always overrides any overlapping writable slot
                }
                out_epoch = 0;
                return true;
            }
            if (!matched_rw) {
                if (!is_store || r.allow_write) {
                    matched_rw = true;
                    rw_epoch = r.target_epoch;
                }
            }
        }
    }
    if (matched_rw) {
        out_epoch = rw_epoch;
        return true;
    }
    return false;
}

bool
Sequencer::isInHccPersistRegion(Addr vaddr) const
{
    uint8_t ep = 0;
    return lookupHccRegion(vaddr, false, ep) && (ep == 0);
}

Sequencer::HccStats::HccStats(statistics::Group *parent)
    : statistics::Group(parent, "hcc"),
      ADD_STAT(invOps, "Number of HCC whole-L1D/epoch invalidate operations"),
      ADD_STAT(invLines, "Number of L1D clean lines invalidated by HCC"),
      ADD_STAT(invPreservedLines, "Number of L1D clean lines preserved by epoch-scoped invalidation"),
      ADD_STAT(flushOps, "Number of HCC whole-L1D/epoch flush operations"),
      ADD_STAT(flushLines, "Number of L1D dirty lines flushed by HCC"),
      ADD_STAT(flushSkippedLines, "Number of L1D dirty lines skipped by epoch-scoped flush"),
      ADD_STAT(flushCycles, "Total cycles stalled on HCC L1D flushes"),
      ADD_STAT(epochPersistentFills, "Number of L1D clean fills tagged persistent (epoch 0)"),
      ADD_STAT(epochPrivateFills, "Number of L1D fills/stores tagged core-private (epoch 1)"),
      ADD_STAT(epochMutableFills, "Number of L1D fills/stores tagged with shared mutable epoch (1..15)"),
      ADD_STAT(norfoStoreAllocs, "Number of L1D store misses allocated locally via No-RFO G_MP")
{}

Sequencer::Sequencer(const Params &p)
    : RubyPort(p),
      m_hcc_coherence_mode(p.hcc_coherence_mode),
      m_hcc_sync_pkt(nullptr),
      m_num_pending_hcc_flushes(0),
      m_hcc_sync_start(0),
      m_hcc_sync_is_flush(false),
      m_hcc_active_epoch(1),
      m_hcc_epoch_mask(0xFFFEu),
      m_hcc_pending_inv_mask(0xFFFFu),
      hccSyncNoopEvent([this]{ hccCompleteSync(); }, "HCC sync noop"),
      hccStats(this),
      m_IncompleteTimes(MachineType_NUM),
      deadlockCheckEvent([this]{ wakeup(); }, "Sequencer deadlock check")
{
    m_outstanding_count = 0;
    s_hcc_sequencers[m_version] = this;

    m_dataCache_ptr = p.dcache;
    m_max_outstanding_requests = p.max_outstanding_requests;
    m_deadlock_threshold = p.deadlock_threshold;

    m_coreId = p.coreid; // for tracking the two CorePair sequencers
    assert(m_max_outstanding_requests > 0);
    assert(m_deadlock_threshold > 0);

    m_unaddressedTransactionCnt = 0;

    m_runningGarnetStandalone = p.garnet_standalone;

    m_num_pending_invs = 0;
    m_cache_inv_pkt = nullptr;

    // These statistical variables are not for display.
    // The profiler will collate these across different
    // sequencers and display those collated statistics.
    m_outstandReqHist.init(10);
    m_latencyHist.init(10);
    m_hitLatencyHist.init(10);
    m_missLatencyHist.init(10);

    for (int i = 0; i < RubyRequestType_NUM; i++) {
        m_typeLatencyHist.push_back(new statistics::Histogram());
        m_typeLatencyHist[i]->init(10);

        m_hitTypeLatencyHist.push_back(new statistics::Histogram());
        m_hitTypeLatencyHist[i]->init(10);

        m_missTypeLatencyHist.push_back(new statistics::Histogram());
        m_missTypeLatencyHist[i]->init(10);
    }

    for (int i = 0; i < MachineType_NUM; i++) {
        m_hitMachLatencyHist.push_back(new statistics::Histogram());
        m_hitMachLatencyHist[i]->init(10);

        m_missMachLatencyHist.push_back(new statistics::Histogram());
        m_missMachLatencyHist[i]->init(10);

        m_IssueToInitialDelayHist.push_back(new statistics::Histogram());
        m_IssueToInitialDelayHist[i]->init(10);

        m_InitialToForwardDelayHist.push_back(new statistics::Histogram());
        m_InitialToForwardDelayHist[i]->init(10);

        m_ForwardToFirstResponseDelayHist.push_back(
            new statistics::Histogram());
        m_ForwardToFirstResponseDelayHist[i]->init(10);

        m_FirstResponseToCompletionDelayHist.push_back(
            new statistics::Histogram());
        m_FirstResponseToCompletionDelayHist[i]->init(10);
    }

    for (int i = 0; i < RubyRequestType_NUM; i++) {
        m_hitTypeMachLatencyHist.push_back(
            std::vector<statistics::Histogram *>());
        m_missTypeMachLatencyHist.push_back(
            std::vector<statistics::Histogram *>());

        for (int j = 0; j < MachineType_NUM; j++) {
            m_hitTypeMachLatencyHist[i].push_back(new statistics::Histogram());
            m_hitTypeMachLatencyHist[i][j]->init(10);

            m_missTypeMachLatencyHist[i].push_back(
                new statistics::Histogram());
            m_missTypeMachLatencyHist[i][j]->init(10);
        }
    }

}

Sequencer::~Sequencer()
{
}

void
Sequencer::llscLoadLinked(const Addr claddr)
{
    fatal_if(m_dataCache_ptr == NULL,
        "%s must have a dcache object to support LLSC requests.", name());
    AbstractCacheEntry *line = m_dataCache_ptr->lookup(claddr);
    if (line) {
        line->setLocked(m_version);
        DPRINTF(LLSC, "LLSC Monitor - inserting load linked - "
                      "addr=0x%lx - cpu=%u\n", claddr, m_version);
    }
}

void
Sequencer::llscClearMonitor(const Addr claddr)
{
    // clear monitor is called for all stores and evictions
    if (m_dataCache_ptr == NULL)
        return;
    AbstractCacheEntry *line = m_dataCache_ptr->lookup(claddr);
    if (line && line->isLocked(m_version)) {
        line->clearLocked();
        DPRINTF(LLSC, "LLSC Monitor - clearing due to store - "
                      "addr=0x%lx - cpu=%u\n", claddr, m_version);
    }
}

bool
Sequencer::llscStoreConditional(const Addr claddr)
{
    fatal_if(m_dataCache_ptr == NULL,
        "%s must have a dcache object to support LLSC requests.", name());
    AbstractCacheEntry *line = m_dataCache_ptr->lookup(claddr);
    if (!line)
        return false;

    DPRINTF(LLSC, "LLSC Monitor - clearing due to "
                  "store conditional - "
                  "addr=0x%lx - cpu=%u\n",
                  claddr, m_version);

    if (line->isLocked(m_version)) {
        line->clearLocked();
        return true;
    } else {
        line->clearLocked();
        return false;
    }
}

bool
Sequencer::llscCheckMonitor(const Addr address)
{
    assert(m_dataCache_ptr != NULL);
    const Addr claddr = makeLineAddress(address);
    AbstractCacheEntry *line = m_dataCache_ptr->lookup(claddr);
    if (!line)
        return false;

    if (line->isLocked(m_version)) {
        return true;
    } else {
        return false;
    }
}

void
Sequencer::llscClearLocalMonitor()
{
    m_dataCache_ptr->clearLockedAll(m_version);
}

void
Sequencer::wakeup()
{
    assert(drainState() != DrainState::Draining);

    // Check for deadlock of any of the requests
    Cycles current_time = curCycle();

    // Check across all outstanding requests
    [[maybe_unused]] int total_outstanding = 0;

    for (const auto &table_entry : m_RequestTable) {
        for (const auto &seq_req : table_entry.second) {
            if (current_time - seq_req.issue_time < m_deadlock_threshold)
                continue;

            panic("Possible Deadlock detected. Aborting!\n version: %d "
                  "request.paddr: 0x%x m_readRequestTable: %d current time: "
                  "%u issue_time: %d difference: %d\n", m_version,
                  seq_req.pkt->getAddr(), table_entry.second.size(),
                  current_time * clockPeriod(), seq_req.issue_time
                  * clockPeriod(), (current_time * clockPeriod())
                  - (seq_req.issue_time * clockPeriod()));
        }
        total_outstanding += table_entry.second.size();
    }

    assert(m_outstanding_count == total_outstanding);

    if (m_outstanding_count > 0) {
        // If there are still outstanding requests, keep checking
        schedule(deadlockCheckEvent, clockEdge(m_deadlock_threshold));
    }
}

int
Sequencer::functionalWrite(Packet *func_pkt)
{
    int num_written = RubyPort::functionalWrite(func_pkt);

    for (const auto &table_entry : m_RequestTable) {
        for (const auto& seq_req : table_entry.second) {
            if (seq_req.functionalWrite(func_pkt))
                ++num_written;
        }
    }
    // Functional writes to addresses being monitored
    // will fail (remove) the monitor entry.
    llscClearMonitor(makeLineAddress(func_pkt->getAddr()));

    return num_written;
}

void Sequencer::resetStats()
{
    m_outstandReqHist.reset();
    m_latencyHist.reset();
    m_hitLatencyHist.reset();
    m_missLatencyHist.reset();
    for (int i = 0; i < RubyRequestType_NUM; i++) {
        m_typeLatencyHist[i]->reset();
        m_hitTypeLatencyHist[i]->reset();
        m_missTypeLatencyHist[i]->reset();
        for (int j = 0; j < MachineType_NUM; j++) {
            m_hitTypeMachLatencyHist[i][j]->reset();
            m_missTypeMachLatencyHist[i][j]->reset();
        }
    }

    for (int i = 0; i < MachineType_NUM; i++) {
        m_missMachLatencyHist[i]->reset();
        m_hitMachLatencyHist[i]->reset();

        m_IssueToInitialDelayHist[i]->reset();
        m_InitialToForwardDelayHist[i]->reset();
        m_ForwardToFirstResponseDelayHist[i]->reset();
        m_FirstResponseToCompletionDelayHist[i]->reset();

        m_IncompleteTimes[i] = 0;
    }
}

// Insert the request in the request table. Return RequestStatus_Aliased
// if the entry was already present.
RequestStatus
Sequencer::insertRequest(PacketPtr pkt, RubyRequestType primary_type,
                         RubyRequestType secondary_type)
{
    // See if we should schedule a deadlock check
    if (!deadlockCheckEvent.scheduled() &&
        drainState() != DrainState::Draining) {
        schedule(deadlockCheckEvent, clockEdge(m_deadlock_threshold));
    }

    if (isTlbiCmdRequest(primary_type)) {
        assert(primary_type == secondary_type);

        switch (primary_type) {
        case RubyRequestType_TLBI_EXT_SYNC_COMP:
            // Don't have to store any data on this
            break;
        case RubyRequestType_TLBI:
        case RubyRequestType_TLBI_SYNC:
            {
                incrementUnaddressedTransactionCnt();

                // returns pair<inserted element, was inserted>
                [[maybe_unused]] auto insert_data = \
                    m_UnaddressedRequestTable.emplace(
                        getCurrentUnaddressedTransactionID(),
                        SequencerRequest(
                            pkt, primary_type, secondary_type, curCycle()));

                // if insert_data.second is false, wasn't inserted
                assert(insert_data.second &&
                       "Another TLBI request with the same ID exists");

                DPRINTF(RubySequencer, "Inserting TLBI request %016x\n",
                        getCurrentUnaddressedTransactionID());

                break;
            }

        default:
            panic("Unexpected TLBI RubyRequestType");
        }

        return RequestStatus_Ready;
    }

    // If command is MemSyncReq, it is used to invalidate the cache.
    // As the cache invalidation requests are already issued in invL1(),
    // there is no need to create a new request for the same here.
    // Instead, return RequestStatus_Aliased, and make the sequencer skip
    // an extra issueRequest
    if (pkt->cmd == MemCmd::MemSyncReq) {
        return RequestStatus_Aliased;
    }

    Addr line_addr = makeLineAddress(pkt->getAddr());
    // Check if there is any outstanding request for the same cache line.
    auto &seq_req_list = m_RequestTable[line_addr];

    // For software prefetches, if the same cache line is already requested we
    // can return aliased and skip emplacing it on the request table, this way
    // we won't need to handle any response at all
    if (pkt->cmd.isSWPrefetch() && seq_req_list.size() > 1) {
        return RequestStatus_Aliased;
    }

    // Create a default entry
    seq_req_list.emplace_back(pkt, primary_type,
        secondary_type, curCycle());
    m_outstanding_count++;

    if (seq_req_list.size() > 1) {
        return RequestStatus_Aliased;
    }

    m_outstandReqHist.sample(m_outstanding_count);

    return RequestStatus_Ready;
}

void
Sequencer::markRemoved()
{
    m_outstanding_count--;
}

void
Sequencer::recordMissLatency(SequencerRequest* srequest, bool llscSuccess,
                             const MachineType respondingMach,
                             bool isExternalHit, Cycles initialRequestTime,
                             Cycles forwardRequestTime,
                             Cycles firstResponseTime)
{
    RubyRequestType type = srequest->m_type;
    Cycles issued_time = srequest->issue_time;
    Cycles completion_time = curCycle();

    assert(curCycle() >= issued_time);
    Cycles total_lat = completion_time - issued_time;

    if ((initialRequestTime != 0) && (initialRequestTime < issued_time)) {
        // if the request was combined in the protocol with an earlier request
        // for the same address, it is possible that it will return an
        // initialRequestTime corresponding the earlier request.  Since Cycles
        // is unsigned, we can't let this request get profiled below.

        total_lat = Cycles(0);
    }

    DPRINTFR(ProtocolTrace, "%15s %3s %10s%20s %6s>%-6s %s %d cycles\n",
             curTick(), m_version, "Seq", llscSuccess ? "Done" : "SC_Failed",
             "", "", printAddress(srequest->pkt->getAddr()), total_lat);

    m_latencyHist.sample(total_lat);
    m_typeLatencyHist[type]->sample(total_lat);

    if (isExternalHit) {
        m_missLatencyHist.sample(total_lat);
        m_missTypeLatencyHist[type]->sample(total_lat);

        if (respondingMach != MachineType_NUM) {
            m_missMachLatencyHist[respondingMach]->sample(total_lat);
            m_missTypeMachLatencyHist[type][respondingMach]->sample(total_lat);

            if ((issued_time <= initialRequestTime) &&
                (initialRequestTime <= forwardRequestTime) &&
                (forwardRequestTime <= firstResponseTime) &&
                (firstResponseTime <= completion_time)) {

                m_IssueToInitialDelayHist[respondingMach]->sample(
                    initialRequestTime - issued_time);
                m_InitialToForwardDelayHist[respondingMach]->sample(
                    forwardRequestTime - initialRequestTime);
                m_ForwardToFirstResponseDelayHist[respondingMach]->sample(
                    firstResponseTime - forwardRequestTime);
                m_FirstResponseToCompletionDelayHist[respondingMach]->sample(
                    completion_time - firstResponseTime);
            } else {
                m_IncompleteTimes[respondingMach]++;
            }
        }
    } else {
        m_hitLatencyHist.sample(total_lat);
        m_hitTypeLatencyHist[type]->sample(total_lat);

        if (respondingMach != MachineType_NUM) {
            m_hitMachLatencyHist[respondingMach]->sample(total_lat);
            m_hitTypeMachLatencyHist[type][respondingMach]->sample(total_lat);
        }
    }
}

void
Sequencer::writeCallbackScFail(Addr address, DataBlock& data)
{
    llscClearMonitor(address);
    writeCallback(address, data);
}

void
Sequencer::writeCallbackScRemote(Addr address, DataBlock& data,
                                 bool success, bool externalHit,
                                 MachineType mach)
{
    assert(address == makeLineAddress(address));
    assert(m_RequestTable.find(address) != m_RequestTable.end());
    auto &seq_req_list = m_RequestTable[address];
    assert(!seq_req_list.empty());

    SequencerRequest &seq_req = seq_req_list.front();
    assert(seq_req.m_type == RubyRequestType_Store_Conditional);

    llscClearMonitor(address);
    seq_req.pkt->req->setExtraData(success ? 1 : 0);

    recordMissLatency(&seq_req, success, mach, externalHit,
                      Cycles(0), Cycles(0), Cycles(0));
    markRemoved();
    hitCallback(&seq_req, data, success, mach, externalHit, -1,
                Cycles(0), Cycles(0), Cycles(0), false);
    seq_req_list.pop_front();

    if (!seq_req_list.empty()) {
        SequencerRequest &next_req = seq_req_list.front();
        issueRequest(next_req.pkt, next_req.m_second_type);
    } else {
        m_RequestTable.erase(address);
    }
}

void
Sequencer::writeCallbackCBusy(Addr address, DataBlock &data,
                              const bool externalHit, const int cBusy,
                              const MachineType mach,
                              const Cycles initialRequestTime,
                              const Cycles forwardRequestTime,
                              const Cycles firstResponseTime,
                              const bool noCoales)
{
    //
    // Free the whole list as we assume we have had the exclusive access
    // to this cache line when response for the write comes back
    //
    assert(address == makeLineAddress(address));
    assert(m_RequestTable.find(address) != m_RequestTable.end());
    auto &seq_req_list = m_RequestTable[address];

    // Perform hitCallback on every cpu request made to this cache block while
    // ruby request was outstanding. Since only 1 ruby request was made,
    // profile the ruby latency once.
    bool ruby_request = true;
    while (!seq_req_list.empty()) {
        SequencerRequest &seq_req = seq_req_list.front();
        // Atomic Request may be executed remotly in the cache hierarchy
        bool atomic_req =
           ((seq_req.m_type == RubyRequestType_ATOMIC_RETURN) ||
            (seq_req.m_type == RubyRequestType_ATOMIC_NO_RETURN));

        if ((noCoales || atomic_req) && !ruby_request) {
            // Do not process follow-up requests
            // (e.g. if full line no present)
            // Reissue to the cache hierarchy
            issueRequest(seq_req.pkt, seq_req.m_second_type);
            break;
        }

        if (ruby_request) {
            assert(seq_req.m_type != RubyRequestType_LD);
            assert(seq_req.m_type != RubyRequestType_Load_Linked);
            assert(seq_req.m_type != RubyRequestType_IFETCH);
            assert(seq_req.m_type != RubyRequestType_ATOMIC_RETURN);
            assert(seq_req.m_type != RubyRequestType_ATOMIC_NO_RETURN);
        }

        // handle write request
        if ((seq_req.m_type != RubyRequestType_LD) &&
            (seq_req.m_type != RubyRequestType_Load_Linked) &&
            (seq_req.m_type != RubyRequestType_IFETCH)) {
            // LL/SC support (tested with ARMv8)
            bool success = true;

            if (seq_req.m_type != RubyRequestType_Store_Conditional) {
                // Regular stores to addresses being monitored
                // will fail (remove) the monitor entry.
                llscClearMonitor(address);
            } else {
                // Store conditionals must first check the monitor
                // if they will succeed or not
                success = llscStoreConditional(address);
                seq_req.pkt->req->setExtraData(success ? 1 : 0);
            }

            // Handle SLICC block_on behavior for Locked_RMW accesses. NOTE: the
            // address variable here is assumed to be a line address, so when
            // blocking buffers, must check line addresses.
            if (seq_req.m_type == RubyRequestType_Locked_RMW_Read) {
                // blockOnQueue blocks all first-level cache controller queues
                // waiting on memory accesses for the specified address that go
                // to the specified queue. In this case, a Locked_RMW_Write must
                // go to the mandatory_q before unblocking the first-level
                // controller. This will block standard loads, stores, ifetches,
                // etc.
                m_controller->blockOnQueue(address, m_mandatory_q_ptr);
            } else if (seq_req.m_type == RubyRequestType_Locked_RMW_Write) {
                m_controller->unblock(address);
            }

            if (ruby_request) {
                recordMissLatency(&seq_req, success, mach, externalHit,
                                  initialRequestTime, forwardRequestTime,
                                  firstResponseTime);
            }

            markRemoved();
            hitCallback(&seq_req, data, success, mach, externalHit, cBusy,
                        initialRequestTime, forwardRequestTime,
                        firstResponseTime, !ruby_request);
            ruby_request = false;
        } else {
            // handle read request
            assert(!ruby_request);
            markRemoved();
            hitCallback(&seq_req, data, true, mach, externalHit, cBusy,
                        initialRequestTime, forwardRequestTime,
                        firstResponseTime, !ruby_request);
        }
        seq_req_list.pop_front();
    }

    // free all outstanding requests corresponding to this address
    if (seq_req_list.empty()) {
        m_RequestTable.erase(address);
    }
}

bool
Sequencer::processReadCallback(SequencerRequest &seq_req,
                               DataBlock& data,
                               const bool ruby_request,
                               bool externalHit,
                               const MachineType mach,
                               Cycles initialRequestTime,
                               Cycles forwardRequestTime,
                               Cycles firstResponseTime)
{
    if (ruby_request) {
        assert((seq_req.m_type == RubyRequestType_LD) ||
               (seq_req.m_type == RubyRequestType_Load_Linked) ||
               (seq_req.m_type == RubyRequestType_IFETCH));
    }
    if ((seq_req.m_type != RubyRequestType_LD) &&
        (seq_req.m_type != RubyRequestType_Load_Linked) &&
        (seq_req.m_type != RubyRequestType_IFETCH) &&
        (seq_req.m_type != RubyRequestType_REPLACEMENT)) {
        // Write request: reissue request to the cache hierarchy
        issueRequest(seq_req.pkt, seq_req.m_second_type);
        return true;
    }
    return false;

}

void
Sequencer::stashCallback(Addr address)
{
    // Ensure the address is line-aligned
    assert(address == makeLineAddress(address));
    // Ensure the address exists in the request table
    assert(m_RequestTable.find(address) != m_RequestTable.end());

    auto &seq_req_list = m_RequestTable[address];

    // Process all requests for this address
    bool ruby_request = true;
    while (!seq_req_list.empty()) {
        SequencerRequest &seq_req = seq_req_list.front();

        if (ruby_request) {
            // Record latency for the first request
            recordMissLatency(&seq_req, true, MachineType_NUM, false,
                              Cycles(0), Cycles(0), Cycles(0));
        }

        // Mark the request as removed
        markRemoved();

        // Create a dummy data block for hitCallback
        DataBlock dummy_data;

        // Call hitCallback to complete the request
        hitCallback(&seq_req, dummy_data, true, MachineType_NUM, false, -1,
                    Cycles(0), Cycles(0), Cycles(0), false);

        // Remove the request from the list
        seq_req_list.pop_front();

        // Only process the first request as ruby_request
        ruby_request = false;
    }

    // Remove the address from the request table
    m_RequestTable.erase(address);
}

void
Sequencer::readCallbackCBusy(Addr address, DataBlock &data, bool externalHit,
                             const int cBusy, const MachineType mach,
                             Cycles initialRequestTime,
                             Cycles forwardRequestTime,
                             Cycles firstResponseTime,
                             const bool noCoales)
{
    //
    // Free up read requests until we hit the first Write request,
    // noCoales boundary (required on G_MP partial-valid hits), or end of list.
    //
    assert(address == makeLineAddress(address));
    assert(m_RequestTable.find(address) != m_RequestTable.end());
    auto &seq_req_list = m_RequestTable[address];

    // Perform hitCallback on every cpu request made to this cache block while
    // ruby request was outstanding. Since only 1 ruby request was made,
    // profile the ruby latency once.
    bool ruby_request = true;
    while (!seq_req_list.empty()) {
        SequencerRequest &seq_req = seq_req_list.front();
        if (noCoales && !ruby_request) {
            // Reissue next aliased request so G_MP writeMask is checked per-load
            issueRequest(seq_req.pkt, seq_req.m_second_type);
            break;
        }
        if (processReadCallback(seq_req, data, ruby_request, externalHit, mach,
                                initialRequestTime, forwardRequestTime,
                                firstResponseTime)) {
            break;
        }
        if (ruby_request) {
            recordMissLatency(&seq_req, true, mach, externalHit,
                              initialRequestTime, forwardRequestTime,
                              firstResponseTime);
        }
        markRemoved();
        hitCallback(&seq_req, data, true, mach, externalHit, cBusy,
                    initialRequestTime, forwardRequestTime, firstResponseTime,
                    !ruby_request);
        ruby_request = false;
        seq_req_list.pop_front();
    }

    // free all outstanding requests corresponding to this address
    if (seq_req_list.empty()) {
        m_RequestTable.erase(address);
    }
}

void
Sequencer::readDirtyFillCallback(Addr address, DataBlock &data)
{
    // G_MP_FILL -> G_M lazy fill completes a load miss to unwritten bytes of a dirty line.
    // Preserve the existing dirty line's epoch (never demote sticky wildcard 15!).
    m_hcc_preserve_dirty_epoch = true;
    readCallbackCBusy(address, data, true, -1, MachineType_NUM,
                      Cycles(0), Cycles(0), Cycles(0), false);
    m_hcc_preserve_dirty_epoch = false;
}

void
Sequencer::atomicCallbackCBusy(Addr address, DataBlock &data,
                               const bool externalHit, const int cBusy,
                               const MachineType mach,
                               const Cycles initialRequestTime,
                               const Cycles forwardRequestTime,
                               const Cycles firstResponseTime)
{
    //
    // Free the first request (an atomic operation) from the list.
    // Then issue the next request to ruby system as we cannot
    // assume the cache line is present in the cache
    // (the opperation could be performed remotly)
    //
    assert(address == makeLineAddress(address));
    assert(m_RequestTable.find(address) != m_RequestTable.end());
    auto &seq_req_list = m_RequestTable[address];

    // Perform hitCallback only on the first cpu request that
    // issued the ruby request
    bool ruby_request = true;
    while (!seq_req_list.empty()) {
        SequencerRequest &seq_req = seq_req_list.front();

        if (ruby_request) {
            // Check that the request was an atomic memory operation
            // and record the latency
            assert((seq_req.m_type == RubyRequestType_ATOMIC_RETURN) ||
                   (seq_req.m_type == RubyRequestType_ATOMIC_NO_RETURN));
            recordMissLatency(&seq_req, true, mach, externalHit,
                              initialRequestTime, forwardRequestTime,
                              firstResponseTime);
        } else {
            // Read, Write or Atomic request:
            // reissue request to the cache hierarchy
            // (we don't know if op was performed remotly)
            issueRequest(seq_req.pkt, seq_req.m_second_type);
            break;
        }

        // Atomics clean the monitor entry
        llscClearMonitor(address);

        markRemoved();
        ruby_request = false;
        hitCallback(&seq_req, data, true, mach, externalHit, cBusy,
                    initialRequestTime, forwardRequestTime, firstResponseTime,
                    false);
        seq_req_list.pop_front();
    }

    // free all outstanding requests corresponding to this address
    if (seq_req_list.empty()) {
        m_RequestTable.erase(address);
    }
}

void
Sequencer::hitCallback(SequencerRequest *srequest, DataBlock &data,
                       bool llscSuccess, const MachineType mach,
                       const bool externalHit, const int cBusy,
                       const Cycles initialRequestTime,
                       const Cycles forwardRequestTime,
                       const Cycles firstResponseTime,
                       const bool was_coalesced)
{
    warn_once("Replacement policy updates recently became the responsibility "
              "of SLICC state machines. Make sure to setMRU() near callbacks "
              "in .sm files!");

    PacketPtr pkt = srequest->pkt;
    Addr request_address(pkt->getAddr());
    RubyRequestType type = srequest->m_type;

    if (was_coalesced) {
        // Notify the controller about a coalesced request so it can properly
        // account for it in its hit/miss stats and/or train prefetchers
        // (this is protocol-dependent)
        m_controller->notifyCoalesced(request_address, type, pkt->req,
                                      data, externalHit);
    }

    // Load-linked handling
    if (type == RubyRequestType_Load_Linked) {
        Addr line_addr = makeLineAddress(request_address);
        llscLoadLinked(line_addr);
    }

    DPRINTF(RubyHitMiss, "Cache %s at %#x\n",
                         externalHit ? "miss" : "hit",
                         printAddress(request_address));

    // update the data unless it is a non-data-carrying flush
    // Sluice v2 Multi-Class Epoch-Scoped Selective HCC tag stamping on data accesses
    if (m_hcc_coherence_mode >= 1 && m_dataCache_ptr != nullptr &&
        type != RubyRequestType_IFETCH &&
        type != RubyRequestType_FLUSH &&
        type != RubyRequestType_HCC_INV_ALL) {
        Addr line_addr = makeLineAddress(request_address);
        AbstractCacheEntry *entry = m_dataCache_ptr->lookup(line_addr);
        if (entry != nullptr) {
            if (m_hcc_preserve_dirty_epoch) {
                // G_MP_FILL -> G_M: dirty partial line already holds its exact write epoch
                // (1..14 or sticky wildcard 15); never overwrite or demote it on lazy fill.
            } else if (type == RubyRequestType_ST) {
                uint8_t target_ep = m_hcc_active_epoch;
                bool is_priv_region = pkt->req->hasVaddr() &&
                    lookupHccRegion(pkt->req->getVaddr(), true, target_ep);
                if (!is_priv_region) {
                    target_ep = m_hcc_active_epoch;
                }
                // Writes NEVER retain epoch 0. On a fresh fill (externalHit) or brand-new
                // No-RFO alloc (HCC_EPOCH_UNINIT) or local C->G_M store promotion from Epoch 0,
                // initialize tag to target_ep; on a dirty hit, cross-epoch writes promote to
                // sticky wildcard 15, and sticky wildcard 15 is NEVER demoted.
                if (externalHit ||
                    entry->m_hccEpoch == AbstractCacheEntry::HCC_EPOCH_UNINIT ||
                    entry->m_hccEpoch == 0) {
                    entry->m_hccEpoch = target_ep;
                    if (is_priv_region && target_ep == 1) {
                        hccStats.epochPrivateFills++;
                    } else {
                        hccStats.epochMutableFills++;
                    }
                } else if (entry->m_hccEpoch >= 1 && entry->m_hccEpoch <= 14 &&
                           entry->m_hccEpoch != target_ep) {
                    entry->m_hccEpoch = 15;
                }
            } else if (type == RubyRequestType_LD &&
                       (entry->m_Permission == AccessPermission_Maybe_Stale ||
                        entry->m_Permission == AccessPermission_Busy)) {
                // Clean fills (G_IS -> C) run with Busy permission before next_state sets Maybe_Stale.
                // Freshly allocated blocks start with HCC_EPOCH_UNINIT (0xFF), distinct from wildcard 15.
                uint8_t reg_ep = m_hcc_active_epoch;
                bool matched_reg = pkt->req->hasVaddr() &&
                    lookupHccRegion(pkt->req->getVaddr(), false, reg_ep);
                const bool is_uninit =
                    (entry->m_hccEpoch == AbstractCacheEntry::HCC_EPOCH_UNINIT);
                if (externalHit) {
                    if (matched_reg && reg_ep == 0) {
                        if (is_uninit || entry->m_hccEpoch == 0) {
                            entry->m_hccEpoch = 0;
                            hccStats.epochPersistentFills++;
                        }
                    } else if (matched_reg && reg_ep == 1) {
                        if (is_uninit || entry->m_hccEpoch == 0 ||
                            entry->m_hccEpoch == 1) {
                            entry->m_hccEpoch = 1;
                            hccStats.epochPrivateFills++;
                        } else {
                            entry->m_hccEpoch = 15;
                        }
                    } else {
                        uint8_t want_ep = matched_reg ? reg_ep : m_hcc_active_epoch;
                        if (is_uninit || entry->m_hccEpoch == 0) {
                            entry->m_hccEpoch = want_ep;
                            hccStats.epochMutableFills++;
                        } else if (entry->m_hccEpoch != want_ep) {
                            entry->m_hccEpoch = 15;
                        }
                    }
                } else if (matched_reg && reg_ep == 0 && entry->m_hccEpoch != 0) {
                    entry->m_hccEpoch = 0;
                } else if (matched_reg && reg_ep == 1 && entry->m_hccEpoch == 0) {
                    entry->m_hccEpoch = 1;
                } else if (!matched_reg && entry->m_hccEpoch != 0 &&
                           entry->m_hccEpoch != m_hcc_active_epoch &&
                           entry->m_hccEpoch != 15) {
                    entry->m_hccEpoch = 15;
                }
            }
        }
    }

    if (m_ruby_system->getWarmupEnabled()) {
        data.setData(pkt);
    } else if (!pkt->isFlush() && !pkt->isCleanInvalidateRequest()) {
        if ((type == RubyRequestType_LD) || (type == RubyRequestType_IFETCH) ||
            (type == RubyRequestType_RMW_Read) ||
            (type == RubyRequestType_Locked_RMW_Read) ||
            (type == RubyRequestType_Load_Linked) ||
            (type == RubyRequestType_ATOMIC_RETURN)) {

            // For software prefetches, since we've already sent an early
            // response back to the core, we can just ignore this
            if (pkt->cmd.isSWPrefetch()) {
                delete pkt;
                testDrainComplete();
                trySendRetries();
                return;
            }

            pkt->setData(
                data.getData(getOffset(request_address), pkt->getSize()));

           if (type == RubyRequestType_ATOMIC_RETURN) {
               DPRINTF(RubySequencer, "ATOMIC RETURN data %s\n", data);
           } else {
               DPRINTF(RubySequencer, "read data %s\n", data);
           }
        } else if (pkt->req->isSwap()) {
            assert(!pkt->isMaskedWrite());
            std::vector<uint8_t> overwrite_val(pkt->getSize());
            pkt->writeData(&overwrite_val[0]);
            pkt->setData(
                data.getData(getOffset(request_address), pkt->getSize()));
            data.setData(&overwrite_val[0],
                         getOffset(request_address), pkt->getSize());
            DPRINTF(RubySequencer, "swap data %s\n", data);
        } else if (pkt->isAtomicOp()) {
            // Set the data in the packet to the old value in the cache
            pkt->setData(
                data.getData(getOffset(request_address), pkt->getSize()));
            DPRINTF(RubySequencer, "AMO original data %s\n", data);
            // execute AMO operation
            (*(pkt->getAtomicOp()))(
                data.getDataMod(getOffset(request_address)));
            DPRINTF(RubySequencer, "AMO new data %s\n", data);
        } else if (!pkt->isStashOnce() &&
                   (type != RubyRequestType_Store_Conditional ||
                    llscSuccess)) {
            // Types of stores set the actual data here, apart from
            // failed Store Conditional requests
            data.setData(pkt);
            DPRINTF(RubySequencer, "set data %s\n", data);
        }
    }

    // If using the RubyTester, update the RubyTester sender state's
    // subBlock with the recieved data.  The tester will later access
    // this state.
    if (m_usingRubyTester) {
        DPRINTF(RubySequencer, "hitCallback %s 0x%x using RubyTester\n",
                pkt->cmdString(), pkt->getAddr());
        RubyTester::SenderState* testerSenderState =
            pkt->findNextSenderState<RubyTester::SenderState>();
        assert(testerSenderState);
        testerSenderState->subBlock.mergeFrom(data);
    }

    if (m_ruby_system->getWarmupEnabled()) {
        assert(pkt->req);
        delete pkt;
        m_ruby_system->m_cache_recorder->enqueueNextFetchRequest();
    } else if (m_ruby_system->getCooldownEnabled()) {
        delete pkt;
        m_ruby_system->m_cache_recorder->enqueueNextFlushRequest();
    } else {
        pkt->completerBusy = cBusy;
        ruby_hit_callback(pkt);
    }

    testDrainComplete();
    trySendRetries();
}

void
Sequencer::unaddressedCallback(Addr unaddressedReqId,
                               RubyRequestType reqType,
                               const MachineType mach,
                               const Cycles initialRequestTime,
                               const Cycles forwardRequestTime,
                               const Cycles firstResponseTime)
{
    DPRINTF(RubySequencer, "unaddressedCallback ID:%08x type:%d\n",
            unaddressedReqId, reqType);

    switch (reqType) {
      case RubyRequestType_TLBI_EXT_SYNC:
      {
        // This should trigger the CPU to wait for stale translations
        // and send an EXT_SYNC_COMP once complete.

        // Don't look for the ID in our requestTable.
        // It won't be there because we didn't request this Sync
        ruby_stale_translation_callback(unaddressedReqId);
        break;
      }
      case RubyRequestType_TLBI:
      case RubyRequestType_TLBI_SYNC:
      {
        // These signal that a TLBI operation that this core initiated
        // of the respective type (TLBI or Sync) has finished.

        assert(m_UnaddressedRequestTable.find(unaddressedReqId)
               != m_UnaddressedRequestTable.end());

        {
            SequencerRequest &seq_req =
                m_UnaddressedRequestTable.at(unaddressedReqId);
            assert(seq_req.m_type == reqType);

            PacketPtr pkt = seq_req.pkt;

            ruby_unaddressed_callback(pkt);
            testDrainComplete();
        }

        m_UnaddressedRequestTable.erase(unaddressedReqId);
        break;
      }
      default:
        panic("Unexpected TLBI RubyRequestType");
    }
}

void
Sequencer::completeHitCallback(std::vector<PacketPtr> & mylist)
{
    for (auto& pkt : mylist) {
        // When Ruby is in warmup or cooldown phase, the requests come
        // from the cache recorder. They do not track which port to use
        // and do not need to send the response back
        if (!m_ruby_system->getWarmupEnabled()
                && !m_ruby_system->getCooldownEnabled()) {
            RubyPort::SenderState *ss =
                safe_cast<RubyPort::SenderState *>(pkt->senderState);
            MemResponsePort *port = ss->port;
            assert(port != NULL);

            pkt->senderState = ss->predecessor;

            if (pkt->cmd != MemCmd::WriteReq) {
                // for WriteReq, we keep the original senderState until
                // writeCompleteCallback
                delete ss;
            }

            port->hitCallback(pkt);
            trySendRetries();
        }
    }

    RubySystem *rs = m_ruby_system;
    if (m_ruby_system->getWarmupEnabled()) {
        rs->m_cache_recorder->enqueueNextFetchRequest();
    } else if (m_ruby_system->getCooldownEnabled()) {
        rs->m_cache_recorder->enqueueNextFlushRequest();
    } else {
        testDrainComplete();
    }
}

void
Sequencer::invL1Callback()
{
    // Since L1 invalidate is currently done with paddr = 0
    assert(m_cache_inv_pkt && m_num_pending_invs > 0);

    m_num_pending_invs--;

    if (m_num_pending_invs == 0) {
        std::vector<PacketPtr> pkt_list { m_cache_inv_pkt };
        m_cache_inv_pkt = nullptr;
        completeHitCallback(pkt_list);
    }
}

void
Sequencer::invL1()
{
    int size = m_dataCache_ptr->getNumBlocks();
    DPRINTF(RubySequencer,
            "There are %d Invalidations outstanding before Cache Walk\n",
            m_num_pending_invs);
    // Walk the cache
    for (int i = 0; i < size; i++) {
        Addr addr = m_dataCache_ptr->getAddressAtIdx(i);
        // Evict Read-only data
        RubyRequestType request_type = RubyRequestType_REPLACEMENT;
        std::shared_ptr<RubyRequest> msg = std::make_shared<RubyRequest>(
            clockEdge(), m_ruby_system->getBlockSizeBytes(), m_ruby_system,
            addr, 0, 0, request_type, RubyAccessMode_Supervisor,
            nullptr);
        DPRINTF(RubySequencer, "Evicting addr 0x%x\n", addr);
        assert(m_mandatory_q_ptr != NULL);
        Tick latency = cyclesToTicks(
            m_controller->mandatoryQueueLatency(request_type));
        m_mandatory_q_ptr->enqueue(msg, clockEdge(), latency,
                                   m_ruby_system->getRandomization(),
                                   m_ruby_system->getWarmupEnabled());
        m_num_pending_invs++;
    }
    DPRINTF(RubySequencer,
            "There are %d Invalidations outstanding after Cache Walk\n",
            m_num_pending_invs);
}

void
Sequencer::hccCompleteSync()
{
    assert(m_hcc_sync_pkt != nullptr);
    if (m_hcc_sync_is_flush) {
        hccStats.flushCycles += (curCycle() - m_hcc_sync_start);
    }
    std::vector<PacketPtr> pkt_list { m_hcc_sync_pkt };
    m_hcc_sync_pkt = nullptr;
    m_hcc_sync_is_flush = false;
    completeHitCallback(pkt_list);
}

void
Sequencer::hccInvAllCallback(int invalidated_lines)
{
    assert(m_hcc_sync_pkt != nullptr);
    hccStats.invLines += invalidated_lines;
    if (m_dataCache_ptr != nullptr && m_hcc_pending_inv_mask != 0xFFFFu) {
        hccStats.invPreservedLines += m_dataCache_ptr->countCleanEntries();
    }
    m_hcc_pending_inv_mask = 0xFFFFu;
    hccCompleteSync();
}

void
Sequencer::hccNoRfoAllocCallback(Addr address)
{
    hccStats.norfoStoreAllocs++;
    if (m_dataCache_ptr != nullptr) {
        AbstractCacheEntry *entry = m_dataCache_ptr->lookup(makeLineAddress(address));
        if (entry != nullptr) {
            entry->m_hccEpoch = AbstractCacheEntry::HCC_EPOCH_UNINIT;
        }
    }
}

void
Sequencer::hccFlushLineCallback()
{
    assert(m_hcc_sync_pkt != nullptr && m_num_pending_hcc_flushes > 0);
    hccStats.flushLines++;
    m_num_pending_hcc_flushes--;
    if (m_num_pending_hcc_flushes == 0) {
        hccCompleteSync();
    }
}

void
Sequencer::hccFlushL1(uint32_t epoch_mask, bool is_selective)
{
    assert(m_dataCache_ptr != nullptr);
    assert(m_num_pending_hcc_flushes == 0);
    int size = m_dataCache_ptr->getNumBlocks();
    for (int i = 0; i < size; i++) {
        Addr addr = m_dataCache_ptr->getAddressAtIdx(i);
        if (addr == 0) {
            continue;
        }
        AbstractCacheEntry *entry = m_dataCache_ptr->lookup(addr);
        if (entry && entry->m_Permission == AccessPermission_Read_Write) {
            uint32_t bit = 1u << (entry->m_hccEpoch & 0xFu);
            if ((epoch_mask & bit) == 0) {
                hccStats.flushSkippedLines++;
                continue;
            }
            RubyRequestType request_type = RubyRequestType_FLUSH;
            std::shared_ptr<RubyRequest> msg = std::make_shared<RubyRequest>(
                clockEdge(), m_ruby_system->getBlockSizeBytes(), m_ruby_system,
                addr, 0, 0, request_type, RubyAccessMode_Supervisor,
                nullptr);
            // Encode selective vs whole-cache flush so G_M->C clean retention applies ONLY to
            // hcc.flush.epoch, while hcc.flush.all always drains and evicts to I.
            msg->m_wfid = is_selective ? 1 : 0;
            assert(m_mandatory_q_ptr != NULL);
            Tick latency = cyclesToTicks(
                m_controller->mandatoryQueueLatency(request_type));
            m_mandatory_q_ptr->enqueue(msg, clockEdge(), latency,
                                       m_ruby_system->getRandomization(),
                                       m_ruby_system->getWarmupEnabled());
            m_num_pending_hcc_flushes++;
        }
    }
    if (m_num_pending_hcc_flushes == 0) {
        schedule(hccSyncNoopEvent, nextCycle());
    }
}

bool
Sequencer::empty() const
{
    return m_RequestTable.empty() &&
           m_UnaddressedRequestTable.empty() &&
           m_hcc_sync_pkt == nullptr &&
           m_hcc_inflight_evict_wbs == 0;
}

RequestStatus
Sequencer::makeRequest(PacketPtr pkt)
{
    // HTM abort signals must be allowed to reach the Sequencer
    // the same cycle they are issued. They cannot be retried.
    if ((m_outstanding_count >= m_max_outstanding_requests) &&
        !pkt->req->isHTMAbort()) {
        return RequestStatus_BufferFull;
    }

    // Stall all new requests while a whole-L1D HCC inv/flush is in progress
    if (m_hcc_sync_pkt != nullptr) {
        return RequestStatus_BufferFull;
    }

    // Whole-L1D / Epoch-Scoped HCC cache management
    // (hcc.inval.all, hcc.flush.all, hcc.inval.epoch, hcc.flush.epoch)
    if (pkt->req->isWholeCache()) {
        // Also wait for any in-flight G_MI capacity-eviction writebacks to receive WB_Ack
        // so hcc.flush.{epoch,all} strictly drains evicted dirty lines before synchronization!
        if (m_outstanding_count > 0 || m_hcc_inflight_evict_wbs > 0) {
            return RequestStatus_BufferFull;
        }
        m_hcc_sync_pkt = pkt;
        m_hcc_sync_start = curCycle();
        // Selective epoch ops always include wildcard bit 15, never bit 0 unless explicitly set
        const bool is_sel = pkt->req->isEpochSelective();
        const uint32_t eff_mask = is_sel
            ? (m_hcc_epoch_mask | (1u << 15))
            : 0xFFFFu;
        if (pkt->isCleanInvalidateRequest()) {
            // hcc.flush.{all,epoch}: write back dirty lines on GPU-WB (mode 3); no-op otherwise
            m_hcc_sync_is_flush = true;
            hccStats.flushOps++;
            if (m_hcc_coherence_mode == 3) {
                hccFlushL1(eff_mask, is_sel);
            } else {
                schedule(hccSyncNoopEvent, nextCycle());
            }
        } else {
            // hcc.inval.{all,epoch}: invalidate clean lines on DeNovo/GPU-WT/GPU-WB (mode >= 1); no-op on MESI
            m_hcc_sync_is_flush = false;
            m_hcc_pending_inv_mask = eff_mask;
            hccStats.invOps++;
            if (m_hcc_coherence_mode >= 1) {
                RubyRequestType req_type = RubyRequestType_HCC_INV_ALL;
                std::shared_ptr<RubyRequest> msg =
                    std::make_shared<RubyRequest>(
                        clockEdge(), m_ruby_system->getBlockSizeBytes(),
                        m_ruby_system, 0, 0, 0, req_type,
                        RubyAccessMode_Supervisor, nullptr);
                assert(m_mandatory_q_ptr != NULL);
                Tick latency = cyclesToTicks(
                    m_controller->mandatoryQueueLatency(req_type));
                m_mandatory_q_ptr->enqueue(msg, clockEdge(), latency,
                                           m_ruby_system->getRandomization(),
                                           m_ruby_system->getWarmupEnabled());
            } else {
                schedule(hccSyncNoopEvent, nextCycle());
            }
        }
        return RequestStatus_Issued;
    }

    RubyRequestType primary_type = RubyRequestType_NULL;
    RubyRequestType secondary_type = RubyRequestType_NULL;

    if (pkt->isLLSC()) {
        // LL/SC instructions need to be handled carefully by the cache
        // coherence protocol to ensure they follow the proper semantics. In
        // particular, by identifying the operations as atomic, the protocol
        // should understand that migratory sharing optimizations should not
        // be performed (i.e. a load between the LL and SC should not steal
        // away exclusive permission).
        //
        // The following logic works correctly with the semantics
        // of armV8 LDEX/STEX instructions.
        const ProtocolInfo &protocol_info = m_ruby_system->getProtocolInfo();

        if (pkt->isWrite()) {
            DPRINTF(RubySequencer, "Issuing SC\n");
            primary_type = RubyRequestType_Store_Conditional;
            if (protocol_info.getUseSecondaryStoreConditional()) {
                secondary_type = RubyRequestType_Store_Conditional;
            } else {
                secondary_type = RubyRequestType_ST;
            }
        } else {
            DPRINTF(RubySequencer, "Issuing LL\n");
            assert(pkt->isRead());
            primary_type = RubyRequestType_Load_Linked;
            if (protocol_info.getUseSecondaryLoadLinked()) {
                secondary_type = RubyRequestType_Load_Linked;
            } else {
                secondary_type = RubyRequestType_LD;
            }
        }
    } else if (pkt->req->isLockedRMW()) {
        //
        // x86 locked instructions are translated to store cache coherence
        // requests because these requests should always be treated as read
        // exclusive operations and should leverage any migratory sharing
        // optimization built into the protocol.
        //
        if (pkt->isWrite()) {
            DPRINTF(RubySequencer, "Issuing Locked RMW Write\n");
            primary_type = RubyRequestType_Locked_RMW_Write;
        } else {
            DPRINTF(RubySequencer, "Issuing Locked RMW Read\n");
            assert(pkt->isRead());
            primary_type = RubyRequestType_Locked_RMW_Read;
        }
        secondary_type = RubyRequestType_ST;
    } else if (pkt->req->isTlbiCmd()) {
        primary_type = secondary_type = tlbiCmdToRubyRequestType(pkt);
        DPRINTF(RubySequencer, "Issuing TLBI\n");
    } else if (pkt->isAtomicOp() &&
               (m_ruby_system->getProtocolInfo().getName() == "CHI" ||
                (m_ruby_system->getProtocolInfo().getName() == "HCC_Two_Level" &&
                 (m_hcc_coherence_mode == 2 || m_hcc_coherence_mode == 3)))) {
        if (pkt->req->isAtomicReturn()){
            DPRINTF(RubySequencer, "Issuing ATOMIC RETURN \n");
            primary_type = secondary_type =
                           RubyRequestType_ATOMIC_RETURN;
        } else {
            DPRINTF(RubySequencer, "Issuing ATOMIC NO RETURN\n");
            primary_type = secondary_type = RubyRequestType_ATOMIC_NO_RETURN;
        }
    } else if (pkt->req->hasNoAddr()) {
        primary_type = secondary_type = RubyRequestType_hasNoAddr;
    } else {
        //
        // To support SwapReq, we need to check isWrite() first: a SwapReq
        // should always be treated like a write, but since a SwapReq implies
        // both isWrite() and isRead() are true, check isWrite() first here.
        //
        if (pkt->isStashOnce() && !pkt->isWrite()) {
            if (pkt->isStashOnceUnique()) {
                primary_type = secondary_type = RubyRequestType_Stash_Unique;
            } else if (pkt->isStashOnceShared()) {
                primary_type = secondary_type = RubyRequestType_Stash_Shared;
            }
        } else if (pkt->isWrite()) {
            //
            // Note: M5 packets do not differentiate ST from RMW_Write
            //
            primary_type = secondary_type = RubyRequestType_ST;
        } else if (pkt->isRead()) {
            // hardware transactional memory commands
            if (pkt->req->isHTMCmd()) {
                primary_type = secondary_type = htmCmdToRubyRequestType(pkt);
            } else if (pkt->req->isInstFetch()) {
                primary_type = secondary_type = RubyRequestType_IFETCH;
            } else {
                if (pkt->req->isReadModifyWrite()) {
                    primary_type = RubyRequestType_RMW_Read;
                    secondary_type = RubyRequestType_ST;
                } else {
                    primary_type = secondary_type = RubyRequestType_LD;
                }
            }
        } else if (pkt->isFlush() || pkt->isCleanInvalidateRequest()) {
            primary_type = secondary_type = RubyRequestType_FLUSH;
        } else if (pkt->cmd == MemCmd::MemSyncReq) {
            primary_type = secondary_type = RubyRequestType_REPLACEMENT;
            assert(!m_cache_inv_pkt);
            m_cache_inv_pkt = pkt;
            invL1();
        } else {
            panic("Cannot convert packet [%s] to ruby request\n",
                  pkt->print());
        }
    }

    // Check if the line is blocked for a Locked_RMW
    if (!pkt->req->isMemMgmt() &&
        m_controller->isBlocked(makeLineAddress(pkt->getAddr())) &&
        (primary_type != RubyRequestType_Locked_RMW_Write)) {
        // Return that this request's cache line address aliases with
        // a prior request that locked the cache line. The request cannot
        // proceed until the cache line is unlocked by a Locked_RMW_Write
        return RequestStatus_Aliased;
    }

    RequestStatus status = insertRequest(pkt, primary_type, secondary_type);

    // It is OK to receive RequestStatus_Aliased, it can be considered Issued
    if (status != RequestStatus_Ready && status != RequestStatus_Aliased)
        return status;
    // non-aliased with any existing request in the request table, just issue
    // to the cache
    if (status != RequestStatus_Aliased)
        issueRequest(pkt, secondary_type);

    // TODO: issue hardware prefetches here
    return RequestStatus_Issued;
}

void
Sequencer::issueRequest(PacketPtr pkt, RubyRequestType secondary_type)
{
    assert(pkt != NULL);
    ContextID proc_id = pkt->req->hasContextId() ?
        pkt->req->contextId() : InvalidContextID;

    ContextID core_id = coreId();

    // If valid, copy the pc to the ruby request
    Addr pc = 0;
    if (pkt->req->hasPC()) {
        pc = pkt->req->getPC();
    }

    int blk_size = m_ruby_system->getBlockSizeBytes();

    // check if the packet has data as for example prefetch and flush
    // requests do not
    std::shared_ptr<RubyRequest> msg;
    if (pkt->req->isMemMgmt()) {
        msg = std::make_shared<RubyRequest>(clockEdge(), blk_size,
                                            m_ruby_system,
                                            pc, secondary_type,
                                            RubyAccessMode_Supervisor, pkt,
                                            proc_id, core_id);

        DPRINTFR(ProtocolTrace, "%15s %3s %10s%20s %6s>%-6s %s\n",
                curTick(), m_version, "Seq", "Begin", "", "",
                RubyRequestType_to_string(secondary_type));

        if (pkt->req->isTlbiCmd()) {
            msg->m_isTlbi = true;
            switch (secondary_type) {
              case RubyRequestType_TLBI_EXT_SYNC_COMP:
                msg->m_tlbiTransactionUid = pkt->req->getExtraData();
                break;
              case RubyRequestType_TLBI:
              case RubyRequestType_TLBI_SYNC:
                msg->m_tlbiTransactionUid = \
                    getCurrentUnaddressedTransactionID();
                break;
              default:
                panic("Unexpected TLBI RubyRequestType");
            }
            DPRINTF(RubySequencer, "Issuing TLBI %016x\n",
                    msg->m_tlbiTransactionUid);
        }
    } else {
        msg = std::make_shared<RubyRequest>(clockEdge(), blk_size,
                                            m_ruby_system,
                                            pkt->getAddr(), pkt->getSize(),
                                            pc, secondary_type,
                                            RubyAccessMode_Supervisor, pkt,
                                            PrefetchBit_No, proc_id, core_id);

        if (pkt->isAtomicOp() &&
            ((secondary_type == RubyRequestType_ATOMIC_RETURN) ||
             (secondary_type == RubyRequestType_ATOMIC_NO_RETURN))){
            // Create the blocksize, access mask and atomicops
            uint32_t offset = getOffset(pkt->getAddr());
            std::vector<std::pair<int,AtomicOpFunctor*>> atomicOps;
            atomicOps.push_back(std::make_pair<int,AtomicOpFunctor*>
                                (offset, pkt->getAtomicOp()));

            msg->setWriteMask(offset, pkt->getSize(), atomicOps);
        } else if ((m_hcc_coherence_mode == 2 || m_hcc_coherence_mode == 3) &&
                   (secondary_type == RubyRequestType_ST ||
                    secondary_type == RubyRequestType_Store_Conditional) &&
                   pkt->isWrite() && !pkt->isAtomicOp()) {
            // Populate byte-level writeMask and write data for GPU-WT / GPU-WB
            uint32_t offset = getOffset(pkt->getAddr());
            std::vector<std::pair<int, AtomicOpFunctor *>> noAtomicOps;
            msg->setWriteMask(offset, pkt->getSize(), noAtomicOps);
            msg->m_WTData.setData(pkt->getConstPtr<uint8_t>(), offset,
                                  pkt->getSize());
        } else if (m_hcc_coherence_mode == 3 &&
                   secondary_type == RubyRequestType_LD) {
            // Populate byte-level access mask on GPU-WB loads for Sluice v2 No-RFO G_MP check
            uint32_t offset = getOffset(pkt->getAddr());
            std::vector<std::pair<int, AtomicOpFunctor *>> noAtomicOps;
            msg->setWriteMask(offset, pkt->getSize(), noAtomicOps);
        }

        DPRINTFR(ProtocolTrace, "%15s %3s %10s%20s %6s>%-6s %#x %s\n",
                curTick(), m_version, "Seq", "Begin", "", "",
                printAddress(msg->getPhysicalAddress()),
                RubyRequestType_to_string(secondary_type));
    }

    // hardware transactional memory
    // If the request originates in a transaction,
    // then mark the Ruby message as such.
    if (pkt->isHtmTransactional()) {
        msg->m_htmFromTransaction = true;
        msg->m_htmTransactionUid = pkt->getHtmTransactionUid();
    }

    // Stash Target ID fields
    if (pkt->isStashOnce()) {
        if (pkt->req->hasStashNID()) {
            msg->setStashNID(pkt->req->StashNID());
        }
        if (pkt->req->hasStashLPID()) {
            msg->setStashLPID(pkt->req->StashLPID());
        }
    }

    Tick latency = cyclesToTicks(
                        m_controller->mandatoryQueueLatency(secondary_type));
    assert(latency > 0);

    assert(m_mandatory_q_ptr != NULL);
    m_mandatory_q_ptr->enqueue(msg, clockEdge(), latency,
                               m_ruby_system->getRandomization(),
                               m_ruby_system->getWarmupEnabled());
}

template <class KEY, class VALUE>
std::ostream &
operator<<(std::ostream &out, const std::unordered_map<KEY, VALUE> &map)
{
    for (const auto &[key, values] : map) {
        out << "[ " << key << " =";
        for (const auto &seq_req : values) {
            out << " " << RubyRequestType_to_string(seq_req.m_second_type);
        }
        out << " ]";
    }
    return out;
}

void
Sequencer::print(std::ostream& out) const
{
    out << "[Sequencer: " << m_version
        << ", outstanding requests: " << m_outstanding_count
        << ", request table: " << m_RequestTable
        << "]";
}

void
Sequencer::recordRequestType(SequencerRequestType requestType) {
    DPRINTF(RubyStats, "Recorded statistic: %s\n",
            SequencerRequestType_to_string(requestType));
}

void
Sequencer::evictionCallback(Addr address)
{
    llscClearMonitor(address);
    ruby_eviction_callback(address);
}

void
Sequencer::incrementUnaddressedTransactionCnt()
{
    m_unaddressedTransactionCnt++;
    // Limit m_unaddressedTransactionCnt to 32 bits,
    // top 32 bits should always be zeroed out
    uint64_t aligned_txid = \
        m_unaddressedTransactionCnt << m_ruby_system->getBlockSizeBits();

    if (aligned_txid > 0xFFFFFFFFull) {
        m_unaddressedTransactionCnt = 0;
    }
}

uint64_t
Sequencer::getCurrentUnaddressedTransactionID() const
{
    return (
        uint64_t(m_version & 0xFFFFFFFF) << 32) |
        (m_unaddressedTransactionCnt << m_ruby_system->getBlockSizeBits()
    );
}

} // namespace ruby
} // namespace gem5
