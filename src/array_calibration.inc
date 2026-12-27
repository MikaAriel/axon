// Included in array.cpp to keep engine internals out of the public ABI.
namespace {
std::string tuning_key(const NumericOptions& o, const Array& a, const Array& b,
                       const Array& out, bool bulk) {
    std::ostringstream s;
    s << o.op << '/' << o.precision << '/' << o.m << '/' << o.n << '/' << o.k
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
template<class T> void check_results(const Desc& cpu, const Desc& gpu) {
    const auto* x=static_cast<const T*>(cpu.data);
    const auto* y=static_cast<const T*>(gpu.data);
    constexpr double eps=sizeof(T)==4 ? 2e-4 : 1e-10;
    for (std::size_t i=0;i<cpu.bytes/sizeof(T);++i)
        require(std::isfinite(x[i]) && std::isfinite(y[i]) &&
                std::abs(x[i]-y[i])<=eps*(1+std::abs(x[i])),
                "CUDA calibration numerical mismatch", AXON_INTERNAL);
}
} // namespace

ArrayPlan ArrayContext::prepare(NumericOptions o, const Array& a, const Array& b,
                                const Array& out, bool bulk) const {
    detail::Comparison c;
    if (state_->config.device == -2 && tunable(o)) {
        auto lookup=[&] {
            std::lock_guard lock(state_->tuning);
            if (state_->choices.empty()) return detail::Comparison{};
            auto it=state_->choices.find(tuning_key(o,a,b,out,bulk));
            return it!=state_->choices.end() ? it->second : detail::Comparison{};
        };
        c=lookup();
        if (c.due()) {
            compare_devices(o,a,b,out,bulk,c.ordinal,c.rounds,true);
            c=lookup();
        }
    }
    return ArrayPlan(std::allocate_shared<detail::ArrayOperation>(
        memory::BudgetAllocator<detail::ArrayOperation>{state_->host},state_,o,a,b,out,bulk,c));
}

void ArrayContext::tune(NumericOptions o, const Array& a, const Array& b, const Array& out,
                        bool bulk, int ordinal, unsigned rounds) const {
    compare_devices(o,a,b,out,bulk,ordinal,rounds,false);
}

void ArrayContext::compare_devices(NumericOptions o, const Array& a, const Array& b, const Array& out,
                                   bool bulk, int ordinal, unsigned rounds, bool refresh) const {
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
    else if (!comparison.try_lock()) return;
    const auto key=tuning_key(o,a,b,out,bulk);
    int previous=ArrayOptions::automatic;
    detail::Comparison c;
    {
        std::lock_guard lock(state_->tuning);
        auto it=state_->choices.find(key);
        if (refresh) {
            if (it==state_->choices.end() || !it->second.due()) return;
            it->second.last_attempt=Clock::now();
        }
        if (it!=state_->choices.end()) {
            previous=it->second.device;
            c.revision=it->second.revision;
        }
    }
    std::size_t available=opts.calibration_budget_bytes;
    for (auto* ex : {&a,&b,&out,&out}) {
        if (!*ex) continue;
        const auto& d=ex->desc_;
        require(d.device<0, "device-resident arrays already select their CUDA device");
        const auto align=ex->pinned() ? std::max<long>(4096,sysconf(_SC_PAGESIZE)) : memory::block_alignment;
        auto bytes=rounded(d.bytes+reinterpret_cast<uintptr_t>(d.data)%64,align);
        require(bytes<=available, "array calibration budget exceeded",9);
        available-=bytes;
    }
    auto start=Clock::now();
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
        for (std::size_t i=0;i<n/(d.precision/8);++i) {
            auto v=(static_cast<int>((i*7)%31)-15)/32.;
            if (d.precision==32) static_cast<float*>(d.data)[i]=float(v);
            else static_cast<double*>(d.data)[i]=v;
        }
        return Array(mem.storage_,d);
    };
    auto x=synthetic(a), z=synthetic(b), ref=synthetic(out), test=synthetic(out);
    ++c.revision;
    c.ordinal=ordinal;
    c.rounds=rounds;
    auto t=Clock::now();
    auto limited=state_->runtime;
    limited.options_.calibration_budget_bytes=available;
    detail::ArrayOperation cpu(state_,o,x,z,ref,bulk,{},&limited);
    c.cpu.setup_ns=elapsed(t);
    t=Clock::now();
    state_->cuda(ordinal);
    c.device=ordinal;
    detail::ArrayOperation gpu(state_,o,x,z,test,bulk,c);
    c.gpu.setup_ns=elapsed(t);
    auto trial=[&](detail::ArrayOperation& path, Array& result) {
        auto now=Clock::now();
        const int status=path.run(x,z,result);
        require(!status,"calibration execution failed",status);
        return elapsed(now);
    };
    memory::BudgetAllocator<std::uint64_t> alloc{state_->host};
    std::vector<std::uint64_t,decltype(alloc)> host(rounds,alloc),device(rounds,alloc);
    for (unsigned i=0;i<=rounds;++i) {
        std::uint64_t a_ns,b_ns;
        if (i%2) { a_ns=trial(cpu,ref); b_ns=trial(gpu,test); }
        else { b_ns=trial(gpu,test); a_ns=trial(cpu,ref); }
        if (o.precision==32) check_results<float>(ref.desc_,test.desc_);
        else check_results<double>(ref.desc_,test.desc_);
        if (i) { host[i-1]=a_ns; device[i-1]=b_ns; }
        else { c.cpu.first_ns=a_ns; c.gpu.first_ns=b_ns; }
        require(!opts.prepare_budget_us || elapsed(start)/1000<=opts.prepare_budget_us,
                "device comparison exceeded preparation budget",AXON_NUMERIC_UNAVAILABLE);
    }
    std::sort(host.begin(),host.end());
    std::sort(device.begin(),device.end());
    const auto index=opts.profile==Profile::latency ? rounds-1 : rounds/2;
    c.cpu.steady_ns=host[index];
    c.gpu.steady_ns=device[index];
    c.calls=std::max<std::uint64_t>(1,opts.expected_calls);
    c.device=detail::select_device(ordinal,c.cpu,c.gpu,c.calls,previous);
    const auto& selected=c.device<0 ? c.cpu : c.gpu;
    const auto& alternate=c.device<0 ? c.gpu : c.cpu;
    c.last_attempt=Clock::now();
    c.feedback=std::allocate_shared<detail::DeviceFeedback>(
        memory::BudgetAllocator<detail::DeviceFeedback>{state_->host},
        c.last_attempt,selected.steady_ns,alternate.cost(c.calls));
    std::lock_guard lock(state_->tuning);
    state_->choices.insert_or_assign(key,c);
    if (state_->choices.size()>64) {
        auto oldest=std::min_element(state_->choices.begin(),state_->choices.end(),
            [](const auto& x,const auto& y) {
                return x.second.feedback->measured < y.second.feedback->measured;
            });
        state_->choices.erase(oldest);
    }
}
