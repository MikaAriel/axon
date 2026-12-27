// Private binding for one DeviceGraph. The caller cannot obtain a NumPy
// view of any tile, nor the unpublished result of a failed download.
struct TransferBinding {
    Ref graph;
    std::size_t index;
    std::shared_ptr<axon::detail::TransferBuffers> buffers;
    bool busy{};
};
constexpr const char* binding_name="axon.transfer";

PyObject* prepare_transfer(PyObject* obj, PyObject* args, PyObject* kwargs) {
    static const char* names[]{"index","tile_bytes","private_output",nullptr};
    Py_ssize_t index,bytes;
    int private_output=0;
    if (!PyArg_ParseTupleAndKeywords(args,kwargs,"nn|p:_prepare_transfer",
        const_cast<char**>(names),&index,&bytes,&private_output)) return nullptr;
    auto& bound=Box<Chain>::get(obj);
    if (index<0 || std::size_t(index)>=bound.inputs.size() || bytes<4096 || bytes>(16<<20) || bytes%4096)
        throw std::invalid_argument("invalid changing operand or transfer tile size");
    const auto& out=Box<Buffer>::get(bound.out.get()).data.descriptor();
    auto buffers=axon::detail::ArrayBatch::prepare_transfer(bound.owner->ctx,bytes,private_output?nullptr:&out);
    auto binding=std::make_unique<TransferBinding>(
        TransferBinding{Ref(Py_NewRef(obj)),std::size_t(index),std::move(buffers)});
    auto* capsule=PyCapsule_New(binding.get(),binding_name,[](PyObject* cap){
        delete static_cast<TransferBinding*>(PyCapsule_GetPointer(cap,binding_name));
    });
    if (capsule) binding.release();
    return capsule;
}

PyObject* run_transfer(PyObject* obj, PyObject* args, PyObject* kwargs) {
    static const char* names[]{"binding","array","out","batch","resident",nullptr};
    PyObject *cap,*array,*out=Py_None;
    int batch=0,resident=0;
    if (!PyArg_ParseTupleAndKeywords(args,kwargs,"OO|Opp:_transfer",
        const_cast<char**>(names),&cap,&array,&out,&batch,&resident)) return nullptr;
    auto* token=static_cast<TransferBinding*>(PyCapsule_GetPointer(cap,binding_name));
    if (!token) return nullptr;
    if (token->graph.get()!=obj || (resident && (batch || out!=Py_None)) ||
        (!token->buffers->destination && out!=Py_None))
        throw std::invalid_argument("incompatible graph binding or transfer output");
    if (token->busy) return PyErr_Format(PyExc_BlockingIOError,"transfer in use");
    token->busy=true;
    struct Guard { bool& busy; ~Guard() { busy=false; } } guard{token->busy};
    auto& bound=Box<Chain>::get(obj);
    const auto& input=bound.inputs[token->index].descriptor();
    auto& output=Box<Buffer>::get(bound.out.get()).data;
    const auto& result=output.descriptor();
    for (std::size_t j=0;j<bound.inputs.size();++j)
        if (j!=token->index) initialized(bound.inputs[j]);
    const auto type=dtype(input);
    View in{},target{};
    if (!in.capture(array,type)) return nullptr;
    const int rank=batch?3:2;
    if (in.rank!=rank || in.shape[rank-2]!=Index(input.rows) || in.shape[rank-1]!=Index(input.columns))
        throw std::invalid_argument("wrong transfer input shape");
    const Index dims[]{batch?in.shape[0]:1,Index(result.rows),Index(result.columns)};
    Ref value;
    if (!resident) {
        value.reset(out==Py_None?PyArray_SimpleNew(rank,dims+3-rank,type):Py_NewRef(out));
        if (!value || !target.capture(value.get(),type,true)) return nullptr;
        if (target.rank!=rank || !std::equal(dims+3-rank,dims+3,target.shape.begin()) ||
            (batch && in.overlaps(target,input.precision/8)))
            throw std::invalid_argument("wrong transfer output shape or overlapping batch");
    }
    for (Index i=0;i<dims[0];++i) {
        const auto* src=static_cast<const std::byte*>(in.data)+i*input.bytes;
        auto* dst=resident?nullptr:static_cast<std::byte*>(target.data)+i*result.bytes;
        // A write-protected ndarray can still have mutable aliases. Keep
        // the GIL until the last read, except for a proven bytes owner.
        if (!in.current(type)) throw std::invalid_argument("host input changed during execution");
        int status;
        {
            // The ndarray can be rebound while unlocked. Keep the checked
            // byte storage itself alive until after the GIL is restored.
            Ref immutable_owner;
            std::optional<WithoutGIL> unlocked;
            axon::detail::TiledExchange request{*token->buffers,{src,std::size_t(input.bytes)},{},bool(resident)};
            if (!resident && !token->buffers->destination)
                request.exclusive={dst,std::size_t(result.bytes)};
            if (auto* base=host_owner(in); base && PyBytes_CheckExact(base)) {
                const auto addr=reinterpret_cast<uintptr_t>(in.data);
                const auto begin=reinterpret_cast<uintptr_t>(PyBytes_AS_STRING(base));
                const auto size=std::size_t(PyBytes_GET_SIZE(base));
                if (addr<begin || addr-begin>size || in.count*(input.precision/8)>size-(addr-begin))
                    throw std::invalid_argument("view outside immutable input");
                immutable_owner.reset(Py_NewRef(base));
                unlocked.emplace();
            } else {
                request.input_consumed=[](void* ptr) noexcept {
                    static_cast<std::optional<WithoutGIL>*>(ptr)->emplace();
                };
                request.token=&unlocked;
            }
            status=request.execute(bound.plan,bound.inputs,output,token->index);
        }
        if (status) return failure(status);
        if (resident) return Py_NewRef(bound.out.get());
        if (!target.current(type) || !PyArray_ISWRITEABLE(target.array))
            throw std::invalid_argument("host output changed during execution");
        if (token->buffers->destination)
            std::memcpy(dst,token->buffers->destination.descriptor().data,result.bytes);
    }
    return value.release();
}
