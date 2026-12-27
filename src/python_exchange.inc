// One host round trip through an existing bound CUDA graph. The pinned
// endpoints (and only those endpoints) may be accessed without the GIL.
const Native& stage_array(const Context& session, PyObject* obj, const Descriptor& expected) {
    if (!PyArray_CheckExact(obj)) throw TypeError("expected an AXON staging matrix");
    auto* owner = PyArray_BASE(reinterpret_cast<Array*>(obj));
    if (!owner || !Py_IS_TYPE(owner, &Box<Pinned>::type))
        throw std::invalid_argument("staging storage must be AXON pinned memory");
    const auto& p = Box<Pinned>::get(owner);
    if (p.owner != session) throw std::invalid_argument("foreign pinned storage");
    compatible(p.data, expected);
    return p.data;
}

PyObject* exchange(PyObject* obj, PyObject* args, PyObject* kwargs) {
    auto& bound = Box<Chain>::get(obj);
    static const char* names[]{"index", "array", "upload", "download", "out", "batch", nullptr};
    PyObject *array, *pin, *pout, *out = Py_None;
    Py_ssize_t index;
    int batch = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "nOOO|Op:_exchange",
        const_cast<char**>(names), &index, &array, &pin, &pout, &out, &batch)) return nullptr;
    if (index < 0 || std::size_t(index) >= bound.inputs.size())
        throw std::invalid_argument("invalid changing operand");
    const auto& input = bound.inputs[index].descriptor();
    auto& output = Box<Buffer>::get(bound.out.get()).data;
    const auto& result = output.descriptor();
    for (std::size_t i=0; i<bound.inputs.size(); ++i)
        if (i != std::size_t(index)) initialized(bound.inputs[i]);
    View in{}, target{};
    const auto type = dtype(input);
    const int rank = batch ? 3 : 2;
    if (!in.capture(array, type)) return nullptr;
    if (in.rank != rank || in.shape[rank-2] != Index(input.rows) || in.shape[rank-1] != Index(input.columns))
        throw std::invalid_argument("wrong input shape");
    const Index dims[]{batch ? in.shape[0] : 1, Index(result.rows), Index(result.columns)};
    Ref value(out == Py_None ? PyArray_SimpleNew(rank, dims+3-rank, type) : Py_NewRef(out));
    if (!value || !target.capture(value.get(), type, true)) return nullptr;
    if (target.rank != rank || !std::equal(dims+3-rank, dims+3, target.shape.begin()))
        throw std::invalid_argument("wrong output shape");
    const auto item = input.precision / 8;
    if (batch && in.overlaps(target, item))
        throw std::invalid_argument("batch input and output overlap");
    if (pin == Py_None && pout == Py_None) {
        // Caller-owned pins are eligible only for a synchronous single frame.
        // The lease is per allocation, so even disjoint slices of a single
        // owner must use sequential upload and download.
        auto* src_owner = host_owner(in);
        auto* dst_owner = host_owner(target);
        if (batch || !src_owner || !dst_owner || src_owner == dst_owner ||
            !Py_IS_TYPE(src_owner, &Box<Pinned>::type) || !Py_IS_TYPE(dst_owner, &Box<Pinned>::type) ||
            in.overlaps(target, item)) Py_RETURN_NOTIMPLEMENTED;
        const auto source = host(bound.owner, in, input, false);
        auto dest = host(bound.owner, target, result, true);
        if (!source.pinned() || !dest.pinned()) Py_RETURN_NOTIMPLEMENTED;
        int status{};
        {
            WithoutGIL unlocked;
            status = bound.plan.try_exchange(bound.inputs, output, index, source, dest);
        }
        if (status) return failure(status);
        bound.exchanges.record(0);
        bound.owner->exchanges.record(0);
        if (!in.current(type) || !target.current(type) || !PyArray_ISWRITEABLE(target.array))
            throw std::invalid_argument("host array changed during execution");
        return value.release();
    }
    const auto& source = stage_array(bound.owner, pin, input);
    auto dest = stage_array(bound.owner, pout, result);
    // Do not allow direct user views onto either of our DMA endpoints. The
    // ordinary single-frame input and output may alias after the snapshot.
    auto overlaps = [](const View& v, const Descriptor& d, std::size_t width) {
        const auto x = reinterpret_cast<uintptr_t>(v.data), y = reinterpret_cast<uintptr_t>(d.data);
        return x < y + d.bytes && y < x + v.count*width;
    };
    for (const auto* v : {&in, &target})
        if (overlaps(*v, source.descriptor(), item) || overlaps(*v, dest.descriptor(), item))
            throw std::invalid_argument("user buffer overlaps private staging");
    for (Index i=0; i<dims[0]; ++i) {
        std::memcpy(source.descriptor().data, static_cast<const char*>(in.data)+i*input.bytes, input.bytes);
        int status{};
        {
            WithoutGIL unlocked;
            status = bound.plan.try_exchange(bound.inputs, output, index, source, dest);
        }
        if (status) return failure(status);
        if (!target.current(type) || !PyArray_ISWRITEABLE(target.array) ||
            (i+1<dims[0] && !in.current(type)))
            throw std::invalid_argument("host array changed during execution");
        std::memcpy(static_cast<char*>(target.data)+i*result.bytes, dest.descriptor().data, result.bytes);
        bound.exchanges.record(input.bytes + result.bytes);
        bound.owner->exchanges.record(input.bytes + result.bytes);
    }
    return value.release();
}
