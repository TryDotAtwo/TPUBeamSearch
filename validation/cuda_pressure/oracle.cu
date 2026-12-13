// Reuse the pinned donor test's allocation arena; run its production kernels.
#define main unused_donor_union_test_main
#include "stream4_logical_union_cuda_tests.cu"
#undef main
#include "nvtx_ranges.hpp"
#include "static_memory.hpp"
#include "stream3.hpp"
#include "threshold.hpp"
#include <cstring>

namespace {
using U = std::uint32_t;
constexpr U cap = Fixture::cap;
static_assert(cap == 128);

U input() {
    U x;
    if (!(std::cin >> x)) throw std::runtime_error("invalid fixture input");
    return x;
}

template<class T> std::vector<T> get(const T* p, unsigned n) {
    check(cudaDeviceSynchronize());
    std::vector<T> v(n);
    if (n) check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
template<class T> void put(T* p, const std::vector<T>& v) {
    check(cudaDeviceSynchronize());
    if (!v.empty()) check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
}
template<class T> void emit(const std::string& name, const std::vector<T>& v) {
    std::cout << name;
    for (auto x : v) std::cout << ' ' << x;
    std::cout << '\n';
}
void nums(const std::string& name, std::initializer_list<std::uint64_t> v) {
    emit(name, std::vector<std::uint64_t>(v));
}
void rows(const std::string& name, const CandidateMeta* p, U n) {
    const auto v = get(p, n);
    std::vector<U> words(8ULL * n);
    static_assert(sizeof(CandidateMeta) == 8 * sizeof(U));
    if (n) std::memcpy(words.data(), v.data(), n * sizeof(CandidateMeta));
    emit(name, words);
}
template<class T> void histogram(const std::string& name, const T* p) {
    const auto v = get(p, SCORE_BIN_COUNT);
    std::vector<std::uint64_t> pairs;
    for (U i = 0; i < v.size(); ++i) if (v[i]) {
        pairs.push_back(i);
        pairs.push_back(v[i]);
    }
    emit(name, pairs);
}
std::vector<CandidateMeta> input_rows(U n) {
    if (n > cap) throw std::runtime_error("physical input exceeds capacity");
    std::vector<CandidateMeta> result(n);
    for (auto& row : result) {
        std::array<U, 8> words;
        for (auto& w : words) w = input();
        if (words[6] >= SCORE_BIN_COUNT) throw std::runtime_error("invalid score");
        std::memcpy(&row, words.data(), sizeof(row));
    }
    return result;
}

StaticMemoryPlan slots(U batch, U ppm, U world=2) {
    StaticMemoryPlan plan;
    auto& config = plan.config;
    config.world_size = world;
    config.shard_count = 1;
    config.shard_buffer_count = 2;
    config.shard_capacity_candidates = cap;
    config.stream3_batch_candidates = batch;
    config.stream5_recv_capacity_scale_ppm = ppm;
    plan.storage_shard_count = 2;
#include "slots.inc"
    return plan;
}

void sweep(Fixture& f, U cutoff) {
    for (U s = 0; s != 2; ++s) {
        stream4_shard_job_cuda(f.states + s*cap, f.clean + s, f.dirty + s, f.processing + s,
            cutoff, cap, f.key, f.reduced_key, f.value, f.reduced_value, f.score_a, f.score_b,
            f.count_a, f.count_b, f.flags, f.blocks, f.offsets, f.count,
            f.hist_a + s*SCORE_BIN_COUNT, f.hist_b + s*SCORE_BIN_COUNT, f.active + s,
            f.temp, f.temp_bytes, f.stream);
    }
    check(cudaStreamSynchronize(f.stream));
}

void snapshot(Fixture& f, const std::string& name) {
    const auto clean = get(f.clean, 2), dirty = get(f.dirty, 2), active = get(f.active, 2);
    nums(name + "_counts", {clean[0],clean[1],dirty[0],dirty[1]});
    emit(name + "_active", active);
    for (U s = 0; s != 2; ++s) {
        if (clean[s] + dirty[s] > cap) throw std::runtime_error("invalid observed bank size");
        const auto bank = name + (s ? "_b" : "_a");
        rows(bank + "_rows", f.states + s*cap, clean[s] + dirty[s]);
        histogram(bank + "_hist", (active[s] ? f.hist_b : f.hist_a) + s*SCORE_BIN_COUNT);
    }
}

void pressure() {
    Fixture f;
    const U batch = input(), ppm = input(), beam = input(), prior = input(), init = input();
    U stream4_jobs_since_threshold_update = input();
    const U agreed = input(), tail_refresh = input();
    if (agreed > 2 || !batch || !beam) throw std::runtime_error("invalid pressure geometry");
    auto plan = slots(batch, ppm);
    const auto required = plan.config.stream3_batch_candidates + plan.stream5_recv_slot_capacity;
    nums("credits", {plan.stream5_send_slot_capacity, plan.stream5_recv_slot_capacity, required});
    const std::vector<U> clean{input(), input()}, dirty{input(), input()};
    put(f.active, std::vector<U>{0, 1});
    put(f.dirty, clean);
    std::vector<CandidateMeta> tails[2];
    for (U s = 0; s != 2; ++s) {
        if (clean[s] + dirty[s] > cap) throw std::runtime_error("oversized input prefix");
        put(f.states + s*cap, input_rows(clean[s]));
        tails[s] = input_rows(dirty[s]);
    }
    // Prepare the two last committed per-bank publications, then append the
    // dirty tails. The publications deliberately exclude those tails.
    sweep(f, UINT32_THRESHOLD_MAX);
    if (get(f.clean, 2) != clean) throw std::runtime_error("input clean bank contains duplicates");
    for (U s = 0; s != 2; ++s) put(f.states + s*cap + clean[s], tails[s]);
    put(f.dirty, dirty);
    U *cutoff = f.alloc<U>(2), *initialized = f.alloc<U>(2), *index = f.alloc<U>(1);
    U *hist_snapshot = f.alloc<U>(2);
    auto* hist = f.alloc<std::uint64_t>(SCORE_BIN_COUNT);
    put(cutoff, std::vector<U>{prior, UINT32_THRESHOLD_MAX});
    put(initialized, std::vector<U>{init, 0});
    const auto threshold = [&]() { return get(cutoff + (get(index, 1)[0] & 1U), 1)[0]; };
    StaticDeviceMemory memory;
    memory.streams.clean_count = f.clean;
    memory.streams.dirty_count = f.dirty;
    memory.streams.processing_flag = f.processing;
    std::vector<U> host_clean(2), host_dirty(2), host_processing(2);
    const bool multi_rank = true; // Enter just the rank-local host admission code.
    const auto debug_pipeline_stats = [](const char*, U, U) {};
    const auto check_cuda = [](cudaError_t e, const char*) { check(e); };
    const auto release_completed_stream4_slots_nonblocking = [&]() { check(cudaStreamSynchronize(f.stream)); };
#include "room.inc"
#include "due.inc"
    const auto maybe_run_stream5_threshold_update = [&](bool force_local_request, bool capacity_pressure=true) {
#include "request.inc"
        if (local_request > agreed) throw std::runtime_error("supplied request below local request");
        nums("request", {local_request, agreed});
        if (agreed == 2) sweep(f, threshold());
        snapshot(f, "pre");
        if (!agreed) return false;
        threshold_build_conservative_histogram_cuda(f.hist_a, f.hist_b, f.active, hist_snapshot, hist, 1, 2, f.stream);
        histogram("conservative_hist", hist);
        if (agreed == 2)
            threshold_build_exact_bank_union_histogram_cuda(f.states, f.clean, hist, 1, cap, f.stream);
        histogram("published_input_hist", hist);
        threshold_update_periodic_cuda(hist, cutoff, initialized, index, beam, f.stream);
        if (agreed == 2) sweep(f, threshold());
        return true;
    };
    bool stream3_round_reserved = false;
#include "reserve.inc"
    nums("room_before", {stream3_has_writable_buffer(required)});
    bool rejection = false;
    try {
        if (tail_refresh) maybe_run_stream5_threshold_update(true, false);
        else {
            reserve_stream3_round();
            reserve_stream3_round(); // An admitted round owns the existing credit.
        }
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()).find("Stream3 round cannot reserve local plus remote capacity before launch:") != 0) throw;
        rejection = true;
    }
    nums("admission", {stream3_round_reserved, rejection, stream3_has_writable_buffer(required)});
    const auto active = get(index, 1)[0] & 1U;
    nums("threshold", {threshold(), get(initialized + active, 1)[0], active});
    snapshot(f, "post");
}

void queue() {
    Fixture f;
    const U batch=input(), trigger=input(), reserve=input(), force_dirty=input(), force_clean=input();
    const U current=input();
    put(f.clean, std::vector<U>{input(),input()});
    put(f.dirty, std::vector<U>{input(),input()});
    put(f.processing, std::vector<U>{input(),input()});
    U* writer=f.alloc<U>(1), *flags=f.alloc<U>(2), *list=f.alloc<U>(2), *count=f.alloc<U>(1);
    put(writer, std::vector<U>{current});
    stream3_build_ready_shard_queue_cuda(f.clean, f.dirty, f.processing, writer, flags, list, count,
        1, 2, cap, batch, trigger, force_dirty, force_clean, f.stream, reserve);
    emit("ready",get(list,get(count,1)[0]));
    emit("processing",get(f.processing,2));
    emit("writer",get(writer,1));
}

void collect() {
    Fixture f;
    const U incoming=input(), current=input();
    if (!incoming || incoming>cap) throw std::runtime_error("invalid incoming group size");
    const std::vector<U> clean{input(), input()}, dirty{input(),input()};
    for (U s=0;s<2;++s) if (clean[s]+dirty[s]>cap) throw std::runtime_error("invalid physical counts");
    put(f.clean,clean); put(f.dirty,dirty); put(f.processing,std::vector<U>{input(),input()});
    U* writer=f.alloc<U>(1), *recv=f.alloc<U>(2), *offsets=f.alloc<U>(3), *fatal=f.alloc<U>(1);
    auto* trace=f.alloc<std::uint64_t>(STREAM_FATAL_TRACE_WORDS);
    U* group=f.alloc<U>(1), *base=f.alloc<U>(1), *excess=f.alloc<U>(1), *excess_base=f.alloc<U>(1);
    U* spill_counts=f.alloc<U>(2), *spill_slot=f.alloc<U>(1), *unique=f.alloc<U>(cap), *n=f.alloc<U>(cap);
    auto* payload=f.alloc<CandidateMeta>(cap);
    std::vector<CandidateMeta> values(incoming);
    for (U i=0;i<incoming;++i) values[i] = CandidateMeta{{10+i,0}, i, 7, 0};
    put(payload,values); put(writer,std::vector<U>{current});
    rows("incoming_rows",payload,incoming);
    put(recv,std::vector<U>{0,incoming}); put(offsets,std::vector<U>{0,0,incoming});
    const auto before=get(f.states,2*cap);
    stream3_collect_remote_recv_cuda(payload,recv,offsets,f.states,f.clean,f.dirty,f.processing,
        nullptr,nullptr,spill_counts,spill_slot,writer,group,base,excess,excess_base,f.score_a,
        f.score_b,f.value,f.reduced_value,unique,n,f.count,f.temp,f.temp_bytes,
        incoming,2,1,2,cap,cap,0,f.stream,fatal,trace);
    emit("writer",get(writer,1)); emit("dirty",get(f.dirty,2)); emit("fatal",get(fatal,1));
    emit("fatal_trace",get(trace,get(fatal,1)[0] ? STREAM_FATAL_TRACE_WORDS : 0));
    const auto after_rows=get(f.states,2*cap);
    std::vector<U> changed;
    for (U i=0;i<2*cap;++i)
        if (std::memcmp(&before[i],&after_rows[i],sizeof(CandidateMeta))) changed.push_back(i);
    emit("changed_slots",changed);
    for (U s=0;s<2;++s) {
        auto after=get(f.dirty+s,1)[0];
        if (after<dirty[s] || clean[s]+after>cap) throw std::runtime_error("invalid collector count");
        rows(s ? "new_b_rows" : "new_a_rows",f.states+s*cap+clean[s]+dirty[s],after-dirty[s]);
    }
}

void bounds() {
    const U batch=input(), ppm=input(), sent=input(), world=input();
    if (world < 2 || world > 128) throw std::runtime_error("invalid peer count");
    auto plan=slots(batch,ppm,world);
    std::vector<U> host_send_offset(world+1), host_recv_offset(world+1), host_recv_count(world);
    host_send_offset.back()=sent;
    for (auto& n : host_recv_count) n=input();
    nums("credits",{plan.stream5_send_slot_capacity,plan.stream5_recv_slot_capacity});
    try {
#include "check_send.inc"
#include "check_recv.inc"
        nums("status",{0}); emit("recv_offsets",host_recv_offset);
    } catch(const std::runtime_error& e) {
        auto msg=std::string(e.what());
        if(msg=="stream5 send count exceeds slot capacity") nums("status",{1});
        else if(msg.find("stream5 recv count exceeds slot capacity:")==0) nums("status",{2});
        else if(msg=="stream5 recv count exceeds uint32 range") nums("status",{3});
        else throw;
    }
}
}

int main() {
    try {
        check(cudaSetDevice(0));
        std::string mode; std::cin >> mode;
        if (mode=="pressure") pressure();
        else if (mode=="queue") queue();
        else if (mode=="collect") collect();
        else if (mode=="bounds") bounds();
        else throw std::runtime_error("unknown capture section");
        std::cin >> std::ws;
        if (!std::cin.eof()) throw std::runtime_error("trailing fixture input");
        check(cudaGetLastError()); check(cudaDeviceSynchronize());
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
