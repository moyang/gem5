// ============================================================================
// Work-Stealing Runtime for Heterogeneous Cache-Coherent Systems (HCC + DTS)
//
// Implements the three runtime variants from:
//   Moyang Wang, Tuan Ta, Lin Cheng, Christopher Batten,
//   "Efficiently Supporting Dynamic Task Parallelism on Heterogeneous
//    Cache-Coherent Systems", ISCA 2020 (Figure 3(a), 3(b), 3(c)):
//
//   WS_MODE == 0 : Hardware-Based Cache Coherence (MESI / CHI)  [Fig 3(a)]
//   WS_MODE == 1 : Heterogeneous Cache Coherence (HCC, no DTS)  [Fig 3(b)]
//   WS_MODE == 2 : Direct Task Stealing (HCC + ULI DTS)         [Fig 3(c)]
//   WS_MODE == 3 : Pure Serial Baseline (single thread, zero WS overhead)
// ============================================================================

#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <type_traits>

#ifndef WS_MODE
#define WS_MODE 0
#endif

namespace hcc_ws {

static constexpr int MAX_THREADS = 256;
static constexpr int DEQUE_CAP = 4096;

// ----------------------------------------------------------------------------
// RISC-V RV64GC Hardware Primitives (HCC cache ops, AMOs, LL/SC, ULI, m5ops)
// ----------------------------------------------------------------------------

#if defined(__riscv)

static inline void hcc_cache_invalidate() {
#if WS_MODE == 1 || WS_MODE == 2
    // hcc.inval.all sp: FUNCT12=0x010, rs1=x2(sp), funct3=2, rd=0, opcode=0x0f
    asm volatile(".word 0x0101200f" ::: "memory");
#endif
}

static inline void hcc_cache_flush() {
#if WS_MODE == 1 || WS_MODE == 2
    // hcc.flush.all sp: FUNCT12=0x011, rs1=x2(sp), funct3=2, rd=0, opcode=0x0f
    asm volatile(".word 0x0111200f" ::: "memory");
#endif
}

static inline void hw_fence() {
    asm volatile("fence rw, rw" ::: "memory");
}

static inline int32_t amo_add_w(volatile int32_t *ptr, int32_t val) {
    int32_t prev;
    asm volatile("amoadd.w.aqrl %0, %2, (%1)"
                 : "=r"(prev) : "r"(ptr), "r"(val) : "memory");
    return prev;
}

static inline int32_t amo_or_w(volatile int32_t *ptr, int32_t val) {
    int32_t prev;
    asm volatile("amoor.w.aqrl %0, %2, (%1)"
                 : "=r"(prev) : "r"(ptr), "r"(val) : "memory");
    return prev;
}

static inline uint32_t amo_or_u32(volatile uint32_t *ptr, uint32_t val) {
    uint32_t prev;
    asm volatile("amoor.w.aqrl %0, %2, (%1)"
                 : "=r"(prev) : "r"(ptr), "r"(val) : "memory");
    return prev;
}

static inline uint64_t amo_or_u64(volatile uint64_t *ptr, uint64_t val) {
    uint64_t prev;
    asm volatile("amoor.d.aqrl %0, %2, (%1)"
                 : "=r"(prev) : "r"(ptr), "r"(val) : "memory");
    return prev;
}

static inline int32_t amo_swap_w(volatile int32_t *ptr, int32_t val) {
    int32_t prev;
    asm volatile("amoswap.w.aqrl %0, %2, (%1)"
                 : "=r"(prev) : "r"(ptr), "r"(val) : "memory");
    return prev;
}

static inline bool cas_i32(volatile int32_t *ptr, int32_t expected, int32_t desired) {
    int32_t old_val, fail;
    asm volatile(
        "1:\n"
        "lr.w.aqrl %0, (%2)\n"
        "bne %0, %3, 2f\n"
        "sc.w.aqrl %1, %4, (%2)\n"
        "bnez %1, 1b\n"
        "li %1, 1\n"
        "j 3f\n"
        "2:\n"
        "li %1, 0\n"
        "3:\n"
        : "=&r"(old_val), "=&r"(fail)
        : "r"(ptr), "r"(expected), "r"(desired)
        : "memory");
    return fail != 0;
}

static inline bool cas_u32(volatile uint32_t *ptr, uint32_t expected, uint32_t desired) {
    return cas_i32(reinterpret_cast<volatile int32_t *>(ptr),
                   static_cast<int32_t>(expected),
                   static_cast<int32_t>(desired));
}

static inline bool cas_u64(volatile uint64_t *ptr, uint64_t expected, uint64_t desired) {
    uint64_t old_val, fail;
    asm volatile(
        "1:\n"
        "lr.d.aqrl %0, (%2)\n"
        "bne %0, %3, 2f\n"
        "sc.d.aqrl %1, %4, (%2)\n"
        "bnez %1, 1b\n"
        "li %1, 1\n"
        "j 3f\n"
        "2:\n"
        "li %1, 0\n"
        "3:\n"
        : "=&r"(old_val), "=&r"(fail)
        : "r"(ptr), "r"(expected), "r"(desired)
        : "memory");
    return fail != 0;
}

static inline bool cas_f32(volatile float *ptr, float expected, float desired) {
    uint32_t e, d;
    std::memcpy(&e, &expected, sizeof(e));
    std::memcpy(&d, &desired, sizeof(d));
    return cas_u32(reinterpret_cast<volatile uint32_t *>(ptr), e, d);
}

static inline uint64_t uli_core_id() {
    uint64_t id;
    asm volatile("csrr %0, 0x804" : "=r"(id));
    return id;
}

static inline void uli_set_handler(void (*handler)()) {
    uint64_t addr = reinterpret_cast<uint64_t>(handler);
    asm volatile("csrw 0x005, %0" :: "r"(addr) : "memory"); // utvec
    asm volatile("csrsi 0x004, 1" ::: "memory");            // uie.usie = 1
}

static inline void uli_enable() {
    asm volatile("csrsi 0x000, 1" ::: "memory"); // ustatus.uie = 1
}

static inline void uli_disable() {
    asm volatile("csrci 0x000, 1" ::: "memory"); // ustatus.uie = 0
}

static inline void uli_send_req(uint64_t val) {
    asm volatile("csrw 0x800, %0" :: "r"(val) : "memory");
}

static inline uint64_t uli_recv_resp() {
    uint64_t val;
    asm volatile("csrr %0, 0x801" : "=r"(val) :: "memory");
    return val;
}

static inline uint64_t uli_recv_req() {
    uint64_t val;
    asm volatile("csrr %0, 0x802" : "=r"(val) :: "memory");
    return val;
}

static inline void uli_send_resp(uint64_t val) {
    asm volatile("csrw 0x803, %0" :: "r"(val) : "memory");
}

static inline void m5_reset_stats() {
    register uint64_t a0 asm("a0") = 0;
    register uint64_t a1 asm("a1") = 0;
    asm volatile(".word 0x8000007b" :: "r"(a0), "r"(a1) : "memory");
}

static inline void m5_dump_stats() {
    register uint64_t a0 asm("a0") = 0;
    register uint64_t a1 asm("a1") = 0;
    asm volatile(".word 0x8200007b" :: "r"(a0), "r"(a1) : "memory");
}

#else
// Host fallback for native compile/verification tests
static inline void hcc_cache_invalidate() {}
static inline void hcc_cache_flush() {}
static inline void hw_fence() { __sync_synchronize(); }
static inline int32_t amo_add_w(volatile int32_t *ptr, int32_t val) {
    return __sync_fetch_and_add(ptr, val);
}
static inline int32_t amo_or_w(volatile int32_t *ptr, int32_t val) {
    return __sync_fetch_and_or(ptr, val);
}
static inline uint32_t amo_or_u32(volatile uint32_t *ptr, uint32_t val) {
    return __sync_fetch_and_or(ptr, val);
}
static inline uint64_t amo_or_u64(volatile uint64_t *ptr, uint64_t val) {
    return __sync_fetch_and_or(ptr, val);
}
static inline int32_t amo_swap_w(volatile int32_t *ptr, int32_t val) {
    return __sync_lock_test_and_set(ptr, val);
}
static inline bool cas_i32(volatile int32_t *ptr, int32_t e, int32_t d) {
    return __sync_bool_compare_and_swap(ptr, e, d);
}
static inline bool cas_u32(volatile uint32_t *ptr, uint32_t e, uint32_t d) {
    return __sync_bool_compare_and_swap(ptr, e, d);
}
static inline bool cas_u64(volatile uint64_t *ptr, uint64_t e, uint64_t d) {
    return __sync_bool_compare_and_swap(ptr, e, d);
}
static inline bool cas_f32(volatile float *ptr, float e, float d) {
    uint32_t ei, di;
    std::memcpy(&ei, &e, sizeof(ei));
    std::memcpy(&di, &d, sizeof(di));
    return cas_u32(reinterpret_cast<volatile uint32_t *>(ptr), ei, di);
}
static inline uint64_t uli_core_id() { return 0; }
static inline void uli_set_handler(void (*)()) {}
static inline void uli_enable() {}
static inline void uli_disable() {}
static inline void uli_send_req(uint64_t) {}
static inline uint64_t uli_recv_resp() { return 0; }
static inline uint64_t uli_recv_req() { return 0; }
static inline void uli_send_resp(uint64_t) {}
static inline void m5_reset_stats() {}
static inline void m5_dump_stats() {}
#endif

// Atomic writeMin helper used across Ligra benchmarks (BF, CC)
static inline bool write_min_i32(volatile int32_t *ptr, int32_t new_val) {
    int32_t old_val = amo_or_w(ptr, 0);
    while (new_val < old_val) {
        if (cas_i32(ptr, old_val, new_val)) return true;
        old_val = amo_or_w(ptr, 0);
    }
    return false;
}

static inline void atomic_add_f32(volatile float *ptr, float delta) {
    uint32_t old_bits = amo_or_u32(reinterpret_cast<volatile uint32_t *>(ptr), 0);
    while (true) {
        float old_val;
        std::memcpy(&old_val, &old_bits, sizeof(old_val));
        float new_val = old_val + delta;
        uint32_t new_bits;
        std::memcpy(&new_bits, &new_val, sizeof(new_bits));
        if (cas_u32(reinterpret_cast<volatile uint32_t *>(ptr), old_bits, new_bits)) {
            return;
        }
        old_bits = amo_or_u32(reinterpret_cast<volatile uint32_t *>(ptr), 0);
    }
}

// ----------------------------------------------------------------------------
// Task Base Class (TBB-like API, Figure 2(a) & Figure 3)
// ----------------------------------------------------------------------------

struct alignas(64) Task {
    Task *parent = nullptr;
    volatile int32_t rc = 0;
    volatile int32_t has_stolen_child = 0;
    virtual ~Task() = default;
    virtual void execute() = 0;
};

template <typename Fn>
struct LambdaTask final : public Task {
    Fn fn;
    explicit LambdaTask(Fn &&f) : fn(static_cast<Fn &&>(f)) {}
    void execute() override { fn(); }
};

// ----------------------------------------------------------------------------
// Per-Thread Work-Stealing Deque (cache-line padded to prevent false sharing)
// ----------------------------------------------------------------------------

struct alignas(64) TaskDeque {
    volatile int32_t lock_word = 0;
    int32_t head = 0;
    int32_t tail = 0;
    Task *buf[DEQUE_CAP];

    inline void lock_aq() {
        for (;;) {
#if WS_MODE == 0
            while (lock_word != 0) {}
#endif
            if (amo_swap_w(&lock_word, 1) == 0) break;
        }
    }

    inline void lock_rl() {
        amo_swap_w(&lock_word, 0);
    }

    inline bool empty() const {
        return tail <= head;
    }

    inline void enq(Task *t) {
        int32_t idx = tail & (DEQUE_CAP - 1);
        buf[idx] = t;
        tail++;
    }

    // Local LIFO dequeue from tail
    inline Task *deq() {
        if (tail <= head) return nullptr;
        tail--;
        return buf[tail & (DEQUE_CAP - 1)];
    }

    // Remote FIFO steal from head
    inline Task *steal() {
        if (tail <= head) return nullptr;
        Task *t = buf[head & (DEQUE_CAP - 1)];
        head++;
        return t;
    }
};

struct alignas(64) StealMailbox {
    Task *volatile task = nullptr;
};

struct alignas(64) ThreadRng {
    uint32_t state = 0x1234567u;
    inline int next_victim(int my_tid, int nthreads) {
        if (nthreads <= 1) return 0;
        uint32_t x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        int vid = static_cast<int>(x % static_cast<uint32_t>(nthreads - 1));
        if (vid >= my_tid) vid++;
        return vid;
    }
};

// ----------------------------------------------------------------------------
// Global Runtime State
// ----------------------------------------------------------------------------

struct RuntimeState {
    int num_threads = 1;
    alignas(64) volatile int32_t start_barrier_count = 0;
    alignas(64) volatile int32_t start_go = 0;
    alignas(64) volatile int32_t done_flag = 0;
    alignas(64) volatile int32_t end_barrier_count = 0;

    TaskDeque deques[MAX_THREADS];
    StealMailbox mailboxes[MAX_THREADS];
    ThreadRng rngs[MAX_THREADS];
    pthread_t workers[MAX_THREADS];
    int worker_ids[MAX_THREADS];
};

static inline int32_t read_shared_flag(volatile int32_t *ptr) {
#if WS_MODE == 0 || WS_MODE == 3
    return *ptr;
#else
    return amo_or_w(ptr, 0);
#endif
}

inline RuntimeState g_rt;
inline thread_local int tls_tid = 0;

static inline int current_tid() {
#if defined(__riscv)
    return static_cast<int>(uli_core_id());
#else
    return tls_tid;
#endif
}

// ----------------------------------------------------------------------------
// ULI Trap Handler Trampoline (WS_MODE == 2: Direct Task Stealing)
// ----------------------------------------------------------------------------

#if defined(__riscv) && (WS_MODE == 2)
extern "C" __attribute__((noinline)) void hcc_uli_c_handler() {
    uint64_t req = uli_recv_req();
    if (!(req & 1ULL)) {
        return;
    }
    int thief_id = static_cast<int>((req >> 8) & 0xFFFFULL);
    int my_id = static_cast<int>(uli_core_id());

    Task *t = g_rt.deques[my_id].steal();
    uint64_t resp_payload = 0;
    if (t != nullptr) {
        if (t->parent != nullptr) {
            t->parent->has_stolen_child = 1;
        }
        g_rt.mailboxes[thief_id].task = t;
        // Flush victim's dirty task + user data + mailbox write (no-op on MESI/DeNovo/GPU-WT)
        hcc_cache_flush();
        resp_payload = 1ULL;
    }
    // If deque is now empty, clear ustatus.UPIE (bit 4 = 0x10) so uret leaves
    // ULI disabled until the core spawns new tasks (zero empty-deque ULI traps).
    if (g_rt.deques[my_id].empty()) {
        asm volatile("csrci 0x000, 16" ::: "memory");
    }
    uli_send_resp(static_cast<uint64_t>(thief_id) | (resp_payload << 16));
}

// Naked assembly trampoline preserving all caller-saved integer registers
extern "C" void __attribute__((naked, aligned(4))) hcc_uli_trap_entry() {
    asm volatile(
        "addi sp, sp, -128\n"
        "sd ra,   0(sp)\n"
        "sd t0,   8(sp)\n"
        "sd t1,  16(sp)\n"
        "sd t2,  24(sp)\n"
        "sd t3,  32(sp)\n"
        "sd t4,  40(sp)\n"
        "sd t5,  48(sp)\n"
        "sd t6,  56(sp)\n"
        "sd a0,  64(sp)\n"
        "sd a1,  72(sp)\n"
        "sd a2,  80(sp)\n"
        "sd a3,  88(sp)\n"
        "sd a4,  96(sp)\n"
        "sd a5, 104(sp)\n"
        "sd a6, 112(sp)\n"
        "sd a7, 120(sp)\n"
        "call hcc_uli_c_handler\n"
        "ld ra,   0(sp)\n"
        "ld t0,   8(sp)\n"
        "ld t1,  16(sp)\n"
        "ld t2,  24(sp)\n"
        "ld t3,  32(sp)\n"
        "ld t4,  40(sp)\n"
        "ld t5,  48(sp)\n"
        "ld t6,  56(sp)\n"
        "ld a0,  64(sp)\n"
        "ld a1,  72(sp)\n"
        "ld a2,  80(sp)\n"
        "ld a3,  88(sp)\n"
        "ld a4,  96(sp)\n"
        "ld a5, 104(sp)\n"
        "ld a6, 112(sp)\n"
        "ld a7, 120(sp)\n"
        "addi sp, sp, 128\n"
        ".word 0x00200073\n" // uret
    );
}
#endif

// ----------------------------------------------------------------------------
// Core spawn() and wait() — Exact Implementations of Figure 3(a), 3(b), 3(c)
// ----------------------------------------------------------------------------

inline void spawn(Task *t) {
#if WS_MODE == 3
    // Serial mode: execute inline immediately
    t->execute();
    if (t->parent) t->parent->rc -= 1;
#elif WS_MODE == 0
    // Figure 3(a): Hardware-Based Cache Coherence (MESI / CHI)
    int tid = current_tid();
    g_rt.deques[tid].lock_aq();
    g_rt.deques[tid].enq(t);
    g_rt.deques[tid].lock_rl();
#elif WS_MODE == 1
    // Figure 3(b): Heterogeneous Cache Coherence (no DTS)
    int tid = current_tid();
    g_rt.deques[tid].lock_aq();
    hcc_cache_invalidate();
    g_rt.deques[tid].enq(t);
    hcc_cache_flush();
    g_rt.deques[tid].lock_rl();
#elif WS_MODE == 2
    // Figure 3(c): Direct Task Stealing (HCC + ULI)
    int tid = current_tid();
    uli_disable();
    g_rt.deques[tid].enq(t);
    uli_enable();
#endif
}

inline void try_steal_and_execute(int tid) {
#if WS_MODE == 3
    (void)tid;
    return;
#else
    int n = g_rt.num_threads;
    if (n <= 1) return;

    int vid = g_rt.rngs[tid].next_victim(tid, n);
    Task *t = nullptr;

#if WS_MODE == 0
    // Figure 3(a): Hardware-Based Cache Coherence
    g_rt.deques[vid].lock_aq();
    t = g_rt.deques[vid].steal();
    g_rt.deques[vid].lock_rl();
    if (t) {
        t->execute();
        if (t->parent) amo_add_w(&t->parent->rc, -1);
    }
#elif WS_MODE == 1
    // Figure 3(b): Heterogeneous Cache Coherence (no DTS)
    g_rt.deques[vid].lock_aq();
    hcc_cache_invalidate();
    t = g_rt.deques[vid].steal();
    hcc_cache_flush();
    g_rt.deques[vid].lock_rl();
    if (t) {
        hcc_cache_invalidate();
        t->execute();
        hcc_cache_flush();
        if (t->parent) amo_add_w(&t->parent->rc, -1);
    }
#elif WS_MODE == 2
    // Figure 3(c): Direct Task Stealing (HCC + ULI)
    // Deque is empty while stealing; keep ULI disabled so other idle thieves get
    // an immediate hardware NACK without interrupting this core.
    uli_disable();
    uli_send_req(static_cast<uint64_t>(vid));
    uint64_t resp = 0;
    while ((resp = uli_recv_resp()) == 0) {
        // Wait for single-word ACK or NACK over ULI mesh
    }
    bool is_nack = ((resp >> 1) & 1ULL) != 0;
    bool got_task = (!is_nack) && (((resp >> 24) & 1ULL) != 0);
    if (got_task) {
        hcc_cache_flush();
        hcc_cache_invalidate();
        t = g_rt.mailboxes[tid].task;
        g_rt.mailboxes[tid].task = nullptr;
    }

    if (t) {
        // Cache was just invalidated before reading mailbox; execute stolen task
        t->execute();
        // Flush stolen task's writes before decrementing parent's rc
        hcc_cache_flush();
        if (t->parent) amo_add_w(&t->parent->rc, -1);
    }
#endif
#endif
}

inline void wait(Task *p) {
#if WS_MODE == 3
    (void)p;
    return;
#elif WS_MODE == 0
    // Figure 3(a): Hardware-Based Cache Coherence
    int tid = current_tid();
    while (p->rc > 0) {
        g_rt.deques[tid].lock_aq();
        Task *t = g_rt.deques[tid].deq();
        g_rt.deques[tid].lock_rl();

        if (t) {
            t->execute();
            if (t->parent) amo_add_w(&t->parent->rc, -1);
        } else {
            try_steal_and_execute(tid);
        }
    }
#elif WS_MODE == 1
    // Figure 3(b): Heterogeneous Cache Coherence (no DTS)
    int tid = current_tid();
    while (amo_or_w(&p->rc, 0) > 0) {
        g_rt.deques[tid].lock_aq();
        hcc_cache_invalidate();
        Task *t = g_rt.deques[tid].deq();
        hcc_cache_flush();
        g_rt.deques[tid].lock_rl();

        if (t) {
            t->execute();
            if (t->parent) amo_add_w(&t->parent->rc, -1);
        } else {
            try_steal_and_execute(tid);
        }
    }
    hcc_cache_flush();
    hcc_cache_invalidate();
#elif WS_MODE == 2
    // Figure 3(c): Direct Task Stealing (HCC + ULI)
    int tid = current_tid();
    int32_t rc = p->rc;
    while (rc > 0) {
        uli_disable();
        Task *t = g_rt.deques[tid].deq();
        if (!g_rt.deques[tid].empty()) {
            uli_enable();
        }

        if (t) {
            t->execute();
            if (t->parent) {
                uli_disable();
                if (t->parent->has_stolen_child) {
                    amo_add_w(&t->parent->rc, -1);
                } else {
                    t->parent->rc -= 1;
                }
                if (!g_rt.deques[tid].empty()) {
                    uli_enable();
                }
            }
        } else {
            try_steal_and_execute(tid);
        }

        uli_disable();
        if (p->has_stolen_child) {
            rc = amo_or_w(&p->rc, 0);
        } else {
            rc = p->rc;
        }
        if (!g_rt.deques[tid].empty()) {
            uli_enable();
        }
    }
    if (p->has_stolen_child) {
        hcc_cache_flush();
        hcc_cache_invalidate();
    }
#endif
}

// ----------------------------------------------------------------------------
// High-Level Parallel Patterns (Figure 2(b), 2(c): parallel_invoke, parallel_for)
// ----------------------------------------------------------------------------

template <typename F1, typename F2>
inline void parallel_invoke(F1 &&f1, F2 &&f2) {
#if WS_MODE == 3
    f1();
    f2();
#else
    struct DummyParent final : public Task {
        void execute() override {}
    } parent;
    LambdaTask<F1> t1(static_cast<F1 &&>(f1));
    LambdaTask<F2> t2(static_cast<F2 &&>(f2));
    t1.parent = &parent;
    t2.parent = &parent;
    parent.rc = 2;
    parent.has_stolen_child = 0;

    spawn(&t1);
    // Execute second branch directly on current thread (Cilk/TBB continuation style)
    // or spawn both so either can be stolen:
    spawn(&t2);
    wait(&parent);
#endif
}

template <typename Fn>
inline void parallel_for_rec(int64_t lo, int64_t hi, int64_t grain, const Fn &fn) {
    if (hi - lo <= grain) {
        for (int64_t i = lo; i < hi; ++i) {
            fn(i);
        }
        return;
    }
    int64_t mid = lo + (hi - lo) / 2;
    parallel_invoke(
        [&]() { parallel_for_rec(lo, mid, grain, fn); },
        [&]() { parallel_for_rec(mid, hi, grain, fn); }
    );
}

template <typename Fn>
inline void parallel_for(int64_t lo, int64_t hi, int64_t grain, const Fn &fn) {
    if (lo >= hi) return;
    if (grain < 1) grain = 1;
#if WS_MODE == 3
    for (int64_t i = lo; i < hi; ++i) fn(i);
#else
    parallel_for_rec(lo, hi, grain, fn);
#endif
}

// ----------------------------------------------------------------------------
// Worker Thread Pool Lifecycle & ROI Helpers
// ----------------------------------------------------------------------------

inline void *worker_main(void *arg) {
    int tid = *reinterpret_cast<int *>(arg);
    tls_tid = tid;
    int my_id = current_tid();
    g_rt.rngs[my_id].state = 0x9E3779B9u ^ static_cast<uint32_t>((my_id + 1) * 2654435761u);

#if defined(__riscv) && (WS_MODE == 2)
    uli_set_handler(hcc_uli_trap_entry);
    uli_disable(); // Deque starts empty; spawn() enables ULI
#endif

    // Flush thread init state & wait for ROI start barrier
    hcc_cache_flush();
    amo_add_w(&g_rt.start_barrier_count, 1);
    while (read_shared_flag(&g_rt.start_go) == 0) {
        // Lightweight pre-ROI backoff so waiting workers don't saturate NoC during pthread_create
        for (int k = 0; k < 64; ++k) {
            asm volatile("");
        }
    }
    hcc_cache_invalidate();

    // Work-stealing scheduling loop until main sets done_flag
    while (read_shared_flag(&g_rt.done_flag) == 0) {
        try_steal_and_execute(my_id);
    }

#if defined(__riscv) && (WS_MODE == 2)
    uli_disable();
#endif
    hcc_cache_flush();
    amo_add_w(&g_rt.end_barrier_count, 1);
#if defined(__riscv)
    // Terminate worker cleanly via raw Linux SYS_exit (93), avoiding musl
    // pthread_exit futex races and unmanaged libc stores under GPU-WB.
    asm volatile("li a7, 93\nli a0, 0\necall\n" ::: "a0", "a7", "memory");
#endif
    return nullptr;
}

template <typename RoiFn>
inline void run_with_runtime(int num_threads, RoiFn &&roi_fn) {
    if (num_threads < 1) num_threads = 1;
    if (num_threads > MAX_THREADS) num_threads = MAX_THREADS;
#if WS_MODE == 3
    num_threads = 1;
#endif
    g_rt.num_threads = num_threads;
    g_rt.start_barrier_count = 0;
    g_rt.start_go = 0;
    g_rt.done_flag = 0;
    g_rt.end_barrier_count = 0;
    for (int i = 0; i < num_threads; ++i) {
        g_rt.deques[i].lock_word = 0;
        g_rt.deques[i].head = 0;
        g_rt.deques[i].tail = 0;
        g_rt.mailboxes[i].task = nullptr;
        g_rt.rngs[i].state = 0x9E3779B9u ^ static_cast<uint32_t>((i + 1) * 2654435761u);
    }

    tls_tid = 0;
#if defined(__riscv) && (WS_MODE == 2)
    uli_set_handler(hcc_uli_trap_entry);
    uli_disable(); // Deque starts empty; spawn() enables ULI
#endif

    // Spawn worker threads BEFORE ROI so thread creation is excluded from ROI stats
    for (int i = 1; i < num_threads; ++i) {
        g_rt.worker_ids[i] = i;
        int rc = pthread_create(&g_rt.workers[i], nullptr, worker_main, &g_rt.worker_ids[i]);
        if (rc != 0) {
            fprintf(stderr, "[ws_runtime] pthread_create(%d) failed: %d\n", i, rc);
            std::exit(1);
        }
    }

    // Wait until all workers are ready at the start barrier
    while (read_shared_flag(&g_rt.start_barrier_count) < num_threads - 1) {
        for (int k = 0; k < 32; ++k) {
            asm volatile("");
        }
    }
    hcc_cache_flush();
    hw_fence();

    // ---- BEGIN ROI ----
    m5_reset_stats();
    amo_swap_w(&g_rt.start_go, 1);

    roi_fn();

    amo_swap_w(&g_rt.done_flag, 1);
    while (read_shared_flag(&g_rt.end_barrier_count) < num_threads - 1) {}
    hcc_cache_invalidate();
    m5_dump_stats();
    // ---- END ROI ----

#if defined(__riscv) && (WS_MODE == 2)
    uli_disable();
#endif
    // Workers remain parked until main() exits via exit_group(0).
}

} // namespace hcc_ws
