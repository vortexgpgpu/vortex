// Drive the engine with resident operands, independently of the fetch rate.
#include "tcu/tcu_unit.cpp"
#include "processor.h"

int main(int argc, char **argv) {
  Processor processor;
  auto unit = processor.get_first_core()->tcu_unit();
  auto &platform = SimPlatform::instance();
  platform.reset();
  auto &engine = *unit->impl_;
  using Engine = TcuUnit::Impl;
  Engine::tj_t job;
  job.cta = 0;
  job.seq = 1;
  job.n_frag = 9;
  job.fmt_s = vt::fp16::id;
  job.fmt_d = vt::fp32::id;
  job.a_valid = job.b_valid = true;
  job.a_tmem = job.acc_init = true;
  job.a_base = 96;
  job.pro_done = engine.job_pro_reads(job);
  engine.job_set_descs(job);
  std::string mode = argc > 1 ? argv[1] : "depth";
  if (mode == "depth") {
    std::vector<TcuTbuf::LmemRead> reads;
    for (uint64_t i = 0; i < 1024; i += VX_CFG_MEM_BLOCK_SIZE) {
      reads.push_back({{uint64_t(VX_MEM_LMEM_BASE_ADDR) + i}});
    }
    unit->tbuf()->fill_b(std::move(reads));
    for (int i = 0; i < 512 && unit->tbuf()->filling_b(); ++i) {
      platform.tick();
    }
    // Each cycle loads a step into E; the unit's tick presents it, with B
    // resident for the step just loaded.
    for (int i = 0; i < 17; ++i) {
      engine.job_run(job, false);
      job.b_n = job.n;
      platform.tick();
    }
    std::cout << "pending " << engine.step_wb_.size() << std::endl;
    if (engine.step_wb_.size() != 16) {
      return 1;
    }
    auto due = engine.step_wb_.front().due;
    while (platform.cycles() <= due) {
      platform.tick();
    }
    engine.steps_retire(platform.cycles());
    engine.job_run(job, false);
    std::cout << "issued after retire " << engine.steps_issued_ << std::endl;
    return engine.steps_issued_ != 17;
  }
  if (mode == "copy") {
    job.kind = Engine::tc_kind_t::CP;
    job.a_base = 0;
    job.cols = 8;
    engine.run_ = job;
    engine.run_valid_ = true;
    for (int i = 0; i < 128 && !unit->tbuf()->read_c(VX_MEM_LMEM_BASE_ADDR); ++i) {
      platform.tick();
    }
    if (!unit->tbuf()->read_c(VX_MEM_LMEM_BASE_ADDR)) {
      std::cerr << "no copy response" << std::endl;
      return 2;
    }
    // The stores' columns belong to the warps' CTA.
    engine.tmem_used_ = (Engine::kAllocChunks == 32) ? ~0u : ((1u << Engine::kAllocChunks) - 1);
    engine.tmem_owner_.fill(0);
    instr_trace_t stores[] = {instr_trace_t(1), instr_trace_t(2)};
    SimPortOutArray<instr_trace_t*> src(unit.get(), 2);
    for (uint32_t b = 0; b < 2; ++b) {
      auto &st = stores[b];
      st.wid = b;
      st.tmask.resize(VX_CFG_NUM_THREADS);
      for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
        st.tmask.set(t);
      }
      st.op_type = TcuType::TMEM_ST;
      st.instr_ptr = std::make_shared<Instr>(b);
      st.instr_ptr->set_args(IntrTcuArgs{});
      st.src_data[0].at(0).u = (b * wg_cfg::xtileM << 16) | 64;
      src.at(b).bind(&unit->input(b));
      src.at(b).send(&st, 0);
    }
    engine.tick();
    std::cout << "stores accepted " << unit->input(0).empty() << " " << unit->input(1).empty() << std::endl;
    return unit->input(0).empty() || !unit->input(1).empty();
  }
  if (mode == "mx-store" || mode == "mx-prologue") {
    job.fmt_s = vt::mxfp8::id;
    job.side = 64;
    auto col = job.side + Engine::kFragCols;
    if (mode == "mx-store") {
      engine.span_post(job);
      engine.contract_check("tmem.st", job.cta, col, col + 1, true);
    } else {
      Engine::tj_t prior;
      prior.cta = job.cta;
      prior.taddr = col;
      prior.n_frag = 1;
      engine.span_post(prior);
      engine.pro_check(job);
    }
    std::cerr << "missing MX contract violation" << std::endl;
    return 1;
  }
  if (mode == "alloc") {
    instr_trace_t trace(1);
    trace.wid = 0;
    trace.tmask.resize(VX_CFG_NUM_THREADS);
    trace.dst_data.clear();
    trace.tmask.set(0);
    trace.src_data[0].at(0).u = 32;
    engine.tmem_used_ = 1;
    engine.alloc_wait_[0] = &trace;
    SimPortOut<uint32_t> wire(unit.get());
    SimPortIn<uint32_t> sink(unit.get(), 1);
    wire.bind(&sink);
    uint32_t column = ~0u;
    bool sent = false;
    unit->output(0).bypass_to(wire, [&](instr_trace_t *pkt) {
      sent = true;
      column = pkt->dst_data.empty() ? ~0u : pkt->dst_data.at(0).u;
      return column;
    });
    // The core has already resolved its result link during construction.
    auto &out = unit->Outputs.at(0);
    out.direct_ = nullptr;
    out.resolve_first();
    // An allocation reads the fit of the map a cycle before, and the map
    // changed at reset: it is served on the second cycle.
    engine.tick();
    bool early = sent;
    engine.tick();
    std::cout << "column at send " << column << " map " << engine.tmem_used_ << std::endl;
    return early || !sent || column != 32 || engine.tmem_used_ != 3;
  }
  if (mode == "alloc-after-free") {
    // Block 0 holds a waiting allocation and, in its op slot, a free of
    // chunk 1, while the map changed in the cycle before (the reset). The
    // fit search is registered, so the port takes the free, and the
    // allocation is served two cycles later, at the lowest free run, the
    // chunk just freed.
    instr_trace_t alloc(1);
    alloc.wid = 0;
    alloc.tmask.resize(VX_CFG_NUM_THREADS);
    alloc.dst_data.clear();
    alloc.tmask.set(0);
    alloc.src_data[0].at(0).u = 32;
    instr_trace_t dealloc(2);
    dealloc.wid = 0;
    dealloc.tmask.resize(VX_CFG_NUM_THREADS);
    dealloc.tmask.set(0);
    dealloc.op_type = TcuType::TMEM_DEALLOC;
    dealloc.instr_ptr = std::make_shared<Instr>(2);
    dealloc.instr_ptr->set_args(IntrTcuArgs{});
    dealloc.src_data[0].at(0).u = 32;
    dealloc.src_data[1].at(0).u = 32;
    engine.tmem_used_ = 3;
    engine.tmem_owner_.at(0) = 0;
    engine.tmem_owner_.at(1) = 0;
    engine.alloc_wait_[0] = &alloc;
    engine.op_skid_[0].push_back(&dealloc);
    SimPortOut<uint32_t> wire(unit.get());
    SimPortIn<uint32_t> sink(unit.get(), 1);
    wire.bind(&sink);
    uint32_t column = ~0u;
    int sent_at = -1;
    int cycle = 0;
    unit->output(0).bypass_to(wire, [&](instr_trace_t *pkt) {
      if (pkt == &alloc) {
        sent_at = cycle;
        column = pkt->dst_data.empty() ? ~0u : pkt->dst_data.at(0).u;
      }
      return 0u;
    });
    auto &out = unit->Outputs.at(0);
    out.direct_ = nullptr;
    out.resolve_first();
    bool freed_first = false;
    for (cycle = 1; cycle <= 4 && sent_at < 0; ++cycle) {
      platform.tick();
      // the core takes each response
      while (!sink.empty()) {
        sink.pop();
      }
      freed_first |= (sent_at < 0) && ((engine.tmem_used_ & 2u) == 0);
    }
    std::cout << "allocation served on cycle " << sent_at << " at column " << column << " map " << engine.tmem_used_ << std::endl;
    return !freed_first || sent_at != 3 || column != 32 || engine.tmem_used_ != 3;
  }
  if (mode == "port-held") {
    // The scalar port's response is one register for every block (the
    // RTL's c_rsp_*): blocks 0 and 1 each free a chunk, block 0 first, and
    // block 0's core refuses its result for three cycles. The port then
    // serves no block until block 0 takes its response: block 1's free
    // waits for it, and is served in the cycle it is taken. Block 0's
    // tmem.ld behind its free starts only once the response register no
    // longer holds a response for block 0 (the RTL's rsp_free), the cycle
    // after it is taken.
    instr_trace_t frees[] = {instr_trace_t(1), instr_trace_t(2)};
    std::array<std::unique_ptr<SimPortOut<uint32_t>>, 2> wires;
    std::array<std::unique_ptr<SimPortIn<uint32_t>>, 2> sinks;
    for (uint32_t b = 0; b < 2; ++b) {
      auto &f = frees[b];
      f.wid = b;
      f.tmask.resize(VX_CFG_NUM_THREADS);
      f.tmask.set(0);
      f.op_type = TcuType::TMEM_DEALLOC;
      f.instr_ptr = std::make_shared<Instr>(b);
      f.instr_ptr->set_args(IntrTcuArgs{});
      f.src_data[0].at(0).u = b * Engine::kAllocCols;
      f.src_data[1].at(0).u = Engine::kAllocCols;
      engine.tmem_owner_.at(b) = 0;
      engine.op_skid_[b].push_back(&f);
      wires[b] = std::make_unique<SimPortOut<uint32_t>>(unit.get());
      sinks[b] = std::make_unique<SimPortIn<uint32_t>>(unit.get(), 1);
      wires[b]->bind(sinks[b].get());
      unit->output(b).bypass_to(*wires[b], [](instr_trace_t *) { return 0u; });
      auto &out = unit->Outputs.at(b);
      out.direct_ = nullptr;
      out.resolve_first();
    }
    instr_trace_t load(3);
    load.wid = 0;
    load.tmask.resize(VX_CFG_NUM_THREADS);
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      load.tmask.set(t);
    }
    load.op_type = TcuType::TMEM_LD;
    load.instr_ptr = std::make_shared<Instr>(3);
    load.instr_ptr->set_args(IntrTcuArgs{});
    load.src_data[0].at(0).u = 2 * Engine::kAllocCols;
    engine.tmem_owner_.at(2) = 0;
    engine.op_skid_[0].push_back(&load);
    engine.tmem_used_ = 7;
    // block 0's result refusals, one packet per refused cycle
    SimPortOut<uint64_t> refuse(unit.get());
    refuse.bind(&unit->result_stall_in.at(0), 0);
    uint64_t first = platform.cycles();
    int freed0 = -1, freed1 = -1, loaded = -1;
    for (int cycle = 0; cycle < 8; ++cycle) {
      if (cycle >= 1 && cycle <= 3) {
        refuse.send(platform.cycles(), 0);
      }
      platform.tick();
      for (uint32_t b = 0; b < 2; ++b) {
        while (!sinks[b]->empty()) {
          sinks[b]->pop();
        }
      }
      if (freed0 < 0 && (engine.tmem_used_ & 1u) == 0) {
        freed0 = cycle;
      }
      if (freed1 < 0 && (engine.tmem_used_ & 2u) == 0) {
        freed1 = cycle;
      }
      if (loaded < 0 && engine.op_skid_[0].empty()) {
        loaded = cycle;
      }
    }
    std::cout << "block 0 freed on cycle " << freed0 << ", block 1 on cycle " << freed1
              << ", block 0 loaded on cycle " << loaded << " (from cycle " << first << ")" << std::endl;
    // cycle 0: block 0's free; cycles 1-3: its response is refused; cycle
    // 4: taken, and block 1's free is served; cycle 5: block 0's load.
    return freed0 != 0 || freed1 != 4 || loaded != 5;
  }
  return 2;
}
