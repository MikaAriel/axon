// Included in array.cpp to keep engine internals out of the public ABI.
namespace {
std::string tuning_key(const detail::ArrayState& state, const NumericOptions& o, const Array& a, const Array& b,
                       const Array& out, bool bulk) {
    // A context has one immutable engine once initialized. Only use its
    // identity in this process; never copy a device UUID into public records.
    cpu_set_t mask{};
    if (sched_getaffinity(0, sizeof(mask), &mask)) return {};
    std::ostringstream s;
    s.write(reinterpret_cast<const char*>(&mask), sizeof(mask));
    s << std::fegetround() << '/' << detail::numeric_environment() << '\0';
    s << state.engine->uuid_bytes() << state.ordinal << '/' << o.op << '/' << o.precision << '/' << o.m << '/' << o.n << '/' << o.k
      << '/' << o.lda << '/' << o.ldb << '/' << o.slots << '/' << bulk;
    for (auto* v : {&a, &b, &out}) {
        const auto& d = v->descriptor();
        s << ':' << d.device << '/' << d.rows << '/' << d.columns << '/' << d.stride
          << '/' << d.complex_data << '/' << v->pinned() << '/' << v->immutable()
          << '/' << (reinterpret_cast<uintptr_t>(d.data) % 64);
    }
    return s.str();
}
bool tunable(const NumericOptions& o) {
    return !o.provider && !o.kernel && !o.axon_only && o.vendor_threads==1 &&
           !o.twiddles && !o.twiddle_count && !o.inplace;
}
template<class T> std::span<T> calibration_data(const Desc& d) {
    return {static_cast<T*>(d.data),std::size_t(d.bytes/sizeof(T))};
}
template<class T> bool calibration_matches(const Desc& cpu, const Desc& gpu) {
    return detail::device_results_match<T>(calibration_data<T>(cpu),calibration_data<T>(gpu));
}
void seed_input(const Desc& d, unsigned seed, bool irfft) {
    auto fill=[&](auto values) {
        std::uint32_t state=seed;
        for (auto& value : values) {
            state=1664525u*state+1013904223u;
            value=(int(state>>27)-16)/32.;
        }
        // A real inverse transform requires real DC and Nyquist bins.
        if (irfft) values[1]=values.back()=0;
    };
    if (d.precision==32) fill(calibration_data<float>(d));
    else fill(calibration_data<double>(d));
}
} // namespace

ArrayPlan ArrayContext::prepare(NumericOptions o, const Array& a, const Array& b,
                                const Array& out, bool bulk) const {
    detail::Comparison c;
    if (state_->config.device == -2 && tunable(o)) {
        {
            std::lock_guard lock(state_->tuning);
            if (!state_->choices.empty()) {
                auto it=state_->choices.find(tuning_key(*state_,o,a,b,out,bulk));
                if (it!=state_->choices.end() && it->second.current()) c=it->second.reused();
            }
        }
        if (c.due()) {
            auto fresh=compare_devices(o,a,b,out,bulk,c.ordinal,c.rounds,ComparisonRequest::refresh);
            if (fresh.rounds) c=std::move(fresh);
        }
    }
    return ArrayPlan(std::allocate_shared<detail::ArrayOperation>(
        memory::BudgetAllocator<detail::ArrayOperation>{state_->host},state_,o,a,b,out,bulk,c));
}

void ArrayContext::tune(NumericOptions o, const Array& a, const Array& b, const Array& out,
                        bool bulk, int ordinal, unsigned rounds) const {
    compare_devices(o,a,b,out,bulk,ordinal,rounds,ComparisonRequest::force);
}

ArrayPlan ArrayContext::prepare_tuned(NumericOptions o, const Array& a, const Array& b,
                                       const Array& out, bool bulk) const {
    return prepare_tuned(o,a,b,out,bulk,0,7);
}

ArrayPlan ArrayContext::prepare_tuned(NumericOptions o, const Array& a, const Array& b,
                                       const Array& out, bool bulk, int ordinal, unsigned rounds, bool force) const {
    auto choice=compare_devices(o,a,b,out,bulk,ordinal,rounds,
                                force ? ComparisonRequest::force : ComparisonRequest::missing);
    // Bind the exact decision returned under the comparison lock. Another
    // caller can force a new policy or evict this entry immediately afterwards.
    return ArrayPlan(std::allocate_shared<detail::ArrayOperation>(
        memory::BudgetAllocator<detail::ArrayOperation>{state_->host},state_,o,a,b,out,bulk,choice));
}

ArrayPlan ArrayContext::prepare_tuned(NumericOptions o, const Array& a, const Array& b,
                                       const Array& out, const TuningCosts& costs, bool bulk,
                                       int ordinal, unsigned rounds) const {
    auto choice=compare_devices(o,a,b,out,bulk,ordinal,rounds,ComparisonRequest::missing,&costs);
    if (!choice.rounds) o.provider=AXON_NUMERIC_AXON; // no second search on fallback
    return ArrayPlan(std::allocate_shared<detail::ArrayOperation>(
        memory::BudgetAllocator<detail::ArrayOperation>{state_->host},state_,o,a,b,out,bulk,choice));
}

detail::Comparison ArrayContext::compare_devices(NumericOptions o, const Array& a, const Array& b, const Array& out,
                                   bool bulk, int ordinal, unsigned rounds, ComparisonRequest request,
                                   const TuningCosts* costs) const {
    const bool refresh = request == ComparisonRequest::refresh;
    using Clock=std::chrono::steady_clock;
    auto elapsed=[](auto start) -> std::uint64_t {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
    };
    const auto& opts=state_->runtime.options_;
    require(state_->config.device == -2 && !state_->config.copy_never && !state_->strict &&
            !opts.cache_only && !opts.realtime && ordinal>=0 && rounds>=3 && rounds<=101 && tunable(o),
            "device tuning needs an automatic non-RT plan and 3..101 samples");
    require(a && out && a.storage_->state == state_ && out.storage_->state == state_ &&
            (!b || b.storage_->state == state_) && out.desc_.writable &&
            !overlap(a.desc_,out.desc_) && !overlap(b.desc_,out.desc_),"invalid tuning examples");
    // A caller preparing another plan can reuse its last good measurement
    // while a refresh is running. No lock here is acquired by execute().
    std::unique_lock comparison(state_->comparing,std::defer_lock);
    if (!refresh) comparison.lock();
    else if (!comparison.try_lock()) return {};
    detail::Comparison c;
    if (costs) {
        c.cost=detail::tuning_decision(*costs,opts.expected_calls,true,opts.prepare_budget_us);
        if (c.cost->skipped) {
            // Reuse only an already verified comparison. A miss needs neither
            // CUDA initialization nor synthetic host/device buffers.
            for (auto* ex : {&a,&b,&out})
                require(!*ex || ex->desc_.device<0, "device-resident arrays already select their CUDA device");
            {
                std::lock_guard lock(state_->init);
                require(!state_->engine || state_->ordinal==ordinal, "mixed CUDA devices require separate contexts");
            }
            std::lock_guard lock(state_->tuning);
            if (!state_->choices.empty()) {
                auto it=state_->choices.find(tuning_key(*state_,o,a,b,out,bulk));
                if (it!=state_->choices.end() && it->second.current() && it->second.rounds==rounds)
                    return it->second.reused();
            }
            c.calls=opts.expected_calls;
            c.action=c.cost->skipped;
            return c;
        }
    }
    std::size_t available=opts.calibration_budget_bytes;
    for (auto* ex : {&a,&b,&out,&out}) {
        if (!*ex) continue;
        const auto& d=ex->desc_;
        require(d.device<0, "device-resident arrays already select their CUDA device");
        const auto align=ex->pinned() ? std::max<long>(4096,sysconf(_SC_PAGESIZE)) : memory::block_alignment;
        const auto offset=reinterpret_cast<uintptr_t>(d.data)%64;
        require(d.bytes<=PTRDIFF_MAX-offset,"calibration size overflow");
        auto bytes=rounded(d.bytes+offset,align);
        require(bytes<=available, "array calibration budget exceeded",9);
        available-=bytes;
    }
    // Numeric calibration already includes the twiddle table in its full
    // layout estimate. Even a budget-limited CPU reference needs this table.
    if (o.op != AXON_NUMERIC_MATMUL)
        require((o.precision==32 || o.precision==64) && o.n<=available/(o.precision/8),
                "array calibration budget exceeded by FFT table",9);
    auto start=Clock::now();
    auto check_time=[&] {
        auto spent=elapsed(start)/1000;
        require(!opts.prepare_budget_us || spent<opts.prepare_budget_us,
                "device comparison exceeded preparation budget",AXON_NUMERIC_UNAVAILABLE);
        return opts.prepare_budget_us ? opts.prepare_budget_us-spent : 0;
    };
    state_->cuda(ordinal);
    const auto initialization=elapsed(start);
    const auto key=tuning_key(*state_,o,a,b,out,bulk);
    int previous=ArrayOptions::automatic;
    {
        std::lock_guard lock(state_->tuning);
        auto it=state_->choices.find(key);
        if (it!=state_->choices.end() && !it->second.current()) {
            state_->choices.erase(it);
            it=state_->choices.end();
        }
        if (refresh && it==state_->choices.end()) return {};
        if (it!=state_->choices.end()) {
            if (request!=ComparisonRequest::force && !it->second.due() &&
                (refresh || it->second.rounds==rounds)) return it->second.reused();
            if (refresh && it->second.rounds!=rounds) return it->second.reused();
            if (it->second.due()) it->second.last_attempt=Clock::now();
            previous=it->second.device;
            c.revision=it->second.revision;
        }
    }
    check_time();
    c.action=request==ComparisonRequest::force ? "forced" : c.revision ? "refreshed" : "measured";
    auto synthetic=[&](const Array& ex) {
        if (!ex) return Array{};
        auto d=ex.desc_;
        const auto offset=reinterpret_cast<uintptr_t>(d.data) % 64;
        const auto n=std::size_t(d.bytes);
        require(n<=PTRDIFF_MAX-offset,"calibration size overflow");
        Desc reserve{nullptr,0,(n+offset)/(d.precision/8),1,1,d.precision,0,-1,1};
        auto mem=empty(reserve,ex.pinned());
        d.data=static_cast<std::byte*>(mem.desc_.data)+offset;
        mem.storage_->immutable=ex.immutable();
        d.writable=!ex.immutable();
        return Array(mem.storage_,d);
    };
    auto x=synthetic(a), z=synthetic(b), ref=synthetic(out), test=synthetic(out);
    ++c.revision;
    c.ordinal=ordinal;
    c.rounds=rounds;
    auto t=Clock::now();
    auto limited=state_->runtime;
    limited.options_.calibration_budget_bytes=available;
    limited.options_.prepare_budget_us=check_time();
    NumericSelection selection;
    detail::ArrayOperation cpu(state_,o,x,z,ref,bulk,{},&limited,&selection,opts.expected_calls);
    if (selection.reusable && !selection.dependencies.empty()) {
        auto stamps=std::make_shared<std::vector<detail::NumericFileStamp>>();
        for (auto& path : selection.dependencies) {
            auto& file=stamps->emplace_back(std::move(path));
            if (stat(file.path.c_str(), &file.stamp)) selection.reusable=false;
        }
        c.dependencies=std::move(stamps);
    }
    c.cpu.setup_ns=elapsed(t);
    check_time();
    t=Clock::now();
    c.device=ordinal;
    detail::ArrayOperation gpu(state_,o,x,z,test,bulk,c);
    c.gpu.setup_ns=initialization+elapsed(t);
    auto trial=[&](detail::ArrayOperation& path, Array& result) {
        check_time();
        auto run=[&] {
            const int status=path.run(x,z,result);
            require(!status,"calibration execution failed",status);
        };
        return o.precision==32 ?
            detail::measure_device_call(calibration_data<float>(result.desc_),run) :
            detail::measure_device_call(calibration_data<double>(result.desc_),run);
    };
    using detail::DeviceSample;
    memory::BudgetAllocator<DeviceSample> alloc{state_->host};
    std::vector<DeviceSample,decltype(alloc)> host(rounds,alloc),device(rounds,alloc);
    auto summarize=[&](auto& samples,detail::DeviceTiming& timing) {
        const auto index=opts.profile==Profile::latency ? rounds-1 : rounds/2;
        std::ranges::sort(samples,{},&DeviceSample::consumed_ns);
        timing.steady_ns=samples[index].consumed_ns;
        std::ranges::sort(samples,{},&DeviceSample::execution_ns);
        timing.execution_ns=samples[index].execution_ns;
    };
    c.calls=std::max<std::uint64_t>(1,opts.expected_calls);
    c.previous=previous;
    auto compare=[&](bool validate,detail::DeviceTiming& control,detail::DeviceTiming& challenger) {
        for (unsigned i=0;i<=rounds;++i) {
            check_time();
            const unsigned seed=(validate ? 0x7f00u : 0x100u)+i*173u;
            if (!i || !x.immutable()) seed_input(x.desc_,seed,o.op==AXON_NUMERIC_IRFFT);
            if (z && (!i || !z.immutable())) seed_input(z.desc_,seed+47u,false);
            DeviceSample h,d;
            if (bool(i%2)!=validate) { h=trial(cpu,ref); d=trial(gpu,test); }
            else { d=trial(gpu,test); h=trial(cpu,ref); }
            const bool match=o.precision==32 ? calibration_matches<float>(ref.desc_,test.desc_) :
                                               calibration_matches<double>(ref.desc_,test.desc_);
            if (!match) {
                std::lock_guard lock(state_->tuning);
                state_->choices.erase(key);
                throw NumericError(AXON_INTERNAL,"CUDA calibration numerical mismatch");
            }
            if (i) { host[i-1]=h; device[i-1]=d; }
            else { control.first_ns=h.consumed_ns; challenger.first_ns=d.consumed_ns; }
            check_time();
        }
        summarize(host,control);
        summarize(device,challenger);
        return detail::select_device(ordinal,control,challenger,c.calls,previous);
    };
    c.proposed=compare(false,c.cpu,c.gpu);
    // Freeze the plans. Use new snapshots (and an actual first upload) for
    // the second window, without doubling the calibration buffer budget.
    const auto validation_start=Clock::now();
    if (x.immutable()) { x={}; x=synthetic(a); }
    if (z.immutable()) { z={}; z=synthetic(b); }
    c.validation_cpu.setup_ns=c.cpu.setup_ns;
    c.validation_gpu.setup_ns=c.gpu.setup_ns;
    c.validation_device=compare(true,c.validation_cpu,c.validation_gpu);
    c.validation_ns=elapsed(validation_start);
    c.device=detail::confirm_device(c.proposed,c.validation_device,previous);
    const auto& selected=c.device<0 ? c.validation_cpu : c.validation_gpu;
    const auto& alternate=c.device<0 ? c.validation_gpu : c.validation_cpu;
    c.last_attempt=Clock::now();
    c.feedback=std::allocate_shared<detail::DeviceFeedback>(
        memory::BudgetAllocator<detail::DeviceFeedback>{state_->host},
        c.last_attempt,selected.execution_ns,alternate.execution_ns);
    // Bind the measured plan even if this comparison cannot be cached.
    // Re-preparing with the full budget could select an unmeasured provider.
    if (c.device<0) c.product=cpu.cpu;
    c.calibration_ns=elapsed(start);
    if (key.empty()) return c;
    std::lock_guard lock(state_->tuning);
    if (!selection.reusable || !c.current()) {
        state_->choices.erase(key);
        return c;
    }
    auto saved=c;
    saved.cost.reset(); // estimates belong only to the preparation that supplied them
    if (cpu.workspace || o.op!=AXON_NUMERIC_MATMUL) saved.product.reset();
    state_->choices.insert_or_assign(key,std::move(saved));
    if (state_->choices.size()>64) {
        auto oldest=std::min_element(state_->choices.begin(),state_->choices.end(),
            [](const auto& x,const auto& y) {
                return x.second.feedback->measured < y.second.feedback->measured;
            });
        state_->choices.erase(oldest);
    }
    return c;
}
