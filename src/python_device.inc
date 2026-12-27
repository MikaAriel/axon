// Included by python.cpp. NumPy host views stay mutable. A DeviceArray owns
// separate CUDA storage, reachable from Python only via explicit copies.
namespace py_device {
using Native = axon::Array;
using Descriptor = axon::ArrayDescriptor;
struct DecRef { void operator()(PyObject* p) const { Py_DECREF(p); } };
using Ref = std::unique_ptr<PyObject, DecRef>;
struct WithoutGIL {
    PyThreadState* state = PyEval_SaveThread();
    ~WithoutGIL() { PyEval_RestoreThread(state); }
};

// Instances have no instance dictionary or public constructor. The only
// Python reference in a resident operation is its leaf output handle.
template<class T>
struct Box {
    PyObject_HEAD
    T value;
    static inline PyTypeObject type{};
    static T& get(PyObject* obj) { return reinterpret_cast<Box*>(obj)->value; }
    static PyObject* make(T value) {
        static_assert(std::is_nothrow_move_constructible_v<T>);
        auto* obj = PyObject_New(Box, &type);
        if (obj) std::construct_at(&obj->value, std::move(value));
        return reinterpret_cast<PyObject*>(obj);
    }
    static void destroy(PyObject* obj) {
        std::destroy_at(&get(obj));
        PyObject_Del(obj);
    }
    static int add(PyObject* module, const char* name, PyMethodDef* methods, PyGetSetDef* props = nullptr) {
        if (!type.tp_name) {
            type.ob_base = {PyObject_HEAD_INIT(nullptr) 0};
            type.tp_name = name;
            type.tp_basicsize = sizeof(Box);
            type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION;
            type.tp_dealloc = destroy;
            type.tp_methods = methods;
            type.tp_getset = props;
        }
        if (PyType_Ready(&type) < 0) return -1;
        return PyModule_AddObjectRef(module, name + 5, reinterpret_cast<PyObject*>(&type));
    }
};

// These are Python exchange counters. They are updated under the GIL and
// deliberately kept separate from the native graph's per-node traffic.
struct ExchangeStats {
    std::uint64_t stage_bytes{}, waits{}, direct{};
    void record(std::size_t bytes) {
        stage_bytes += bytes;
        ++waits;
        if (!bytes) ++direct;
    }
    std::string append(std::string json) const {
        json.pop_back();
        return json + ",\"stage_copy_bytes\":" + std::to_string(stage_bytes) +
            ",\"exchange_waits\":" + std::to_string(waits) +
            ",\"pinned_exchanges\":" + std::to_string(direct) + "}";
    }
};

struct Session {
    bool tune;
    std::uint64_t expected;
    int ordinal;
    unsigned rounds;
    ArrayContext ctx;
    ExchangeStats exchanges;
    static ArrayContext create(bool tune, std::uint64_t expected, std::size_t bytes, std::uint64_t micros,
                               int ordinal, bool kernels, PythonBudget managed) {
        RuntimeOptions options;
        options.managed_budget = std::move(managed);
        options.numeric_only = true;
        options.backend = Parallel::serial;
        options.expected_calls = expected;
        options.tune_kernels = kernels;
        options.calibration_budget_bytes = bytes;
        options.prepare_budget_us = micros;
        Runtime runtime(std::move(options));
        runtime.initialize();
        return runtime.arrays({.device = tune ? ArrayOptions::automatic : ordinal,
                               .graph_mode = ArrayGraphMode::replay});
    }
    Session(bool automatic, std::uint64_t calls, std::size_t bytes = 4 * 1024 * 1024,
            std::uint64_t micros = 0, int device = 0, unsigned samples = 7, bool kernels = false, PythonBudget managed = {})
        : tune(automatic), expected(calls), ordinal(device), rounds(samples),
          ctx(create(tune, expected, bytes, micros, ordinal, kernels, std::move(managed))) {}
};
using Context = std::shared_ptr<Session>;
struct Buffer {
    Context owner;
    Native data;
    // Only the private input of a compiled Python expression is shared.
    // Regular graph operands remain independently rebindable by position.
    bool expression_input = false;
};
struct Pinned { Context owner; Native data; };

template<class Operation>
struct Bound {
    Context owner;
    std::vector<Native> inputs;
    Ref out;
    Operation plan;
    struct None {};
    [[no_unique_address]] std::conditional_t<std::is_same_v<Operation, task::ArrayGraphPlan>,
                                             ExchangeStats, None> exchanges{};
};
using Matrix = Bound<ArrayPlan>;
using Row = Bound<OperatorChain>;
using Chain = Bound<task::ArrayGraphPlan>;

struct TypeError : std::invalid_argument { using std::invalid_argument::invalid_argument; };
template<auto function>
PyObject* call(PyObject* obj, PyObject* args, PyObject* kwargs) try {
    return function(obj, args, kwargs);
} catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
  catch (const TypeError& e) { return PyErr_Format(PyExc_TypeError, "%s", e.what()); }
  catch (const std::invalid_argument& e) { return PyErr_Format(PyExc_ValueError, "%s", e.what()); }
  catch (const NumericError& e) {
    return PyErr_Format(e.status == AXON_NUMERIC_BUSY ? PyExc_BlockingIOError : PyExc_RuntimeError, "%s", e.what());
} catch (const std::exception& e) { return PyErr_Format(PyExc_RuntimeError, "%s", e.what()); }

template<auto function>
PyMethodDef method(const char* name, const char* doc) {
    return {name, reinterpret_cast<PyCFunction>(reinterpret_cast<void(*)()>(call<function>)),
            METH_VARARGS | METH_KEYWORDS, doc};
}

PyObject* create_context(PyObject*, PyObject* args, PyObject* kwargs) {
    const char* target = "cuda";
    Py_ssize_t expected = 1, micros = 0, bytes = 4 * 1024 * 1024;
    int ordinal=0, rounds=7, kernels=0;
    PyObject* managed = Py_None;
    static const char* names[]{"device", "expected_calls", "prepare_budget_us", "calibration_budget_bytes",
                               "cuda_ordinal", "tune_rounds", "tune_kernels", "_budget", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|snnniipO:_device_context", const_cast<char**>(names),
                                     &target, &expected, &micros, &bytes, &ordinal, &rounds, &kernels, &managed)) return nullptr;
    if (ordinal<0 || rounds<3 || rounds>101)
        throw std::invalid_argument("invalid CUDA ordinal or tuning rounds");
    const bool tune = std::string_view(target) == "auto";
    if ((!tune && std::string_view(target) != "cuda") || expected <= 0 || micros < 0 || bytes < 0)
        throw std::invalid_argument("expected cuda or auto and a positive call count");
    PythonBudget budget;
    if (managed != Py_None) {
        auto* shared = python_budget(managed);
        if (!shared) return nullptr;
        budget = *shared;
    }
    return Box<Context>::make(std::make_shared<Session>(tune, expected, bytes, micros, ordinal, rounds, kernels, std::move(budget)));
}

const Context& explicit_cuda(PyObject* obj) {
    const auto& s = Box<Context>::get(obj);
    if (s->tune) throw std::invalid_argument("use an explicit CUDA context for resident storage");
    return s;
}

int dtype(const Descriptor& d) { return d.precision == 32 ? NPY_FLOAT32 : NPY_FLOAT64; }

Descriptor layout(std::uint64_t rows, std::uint64_t cols, unsigned bits, int device) {
    if (!rows || !cols || rows > std::uint64_t(PY_SSIZE_T_MAX) / (bits / 8) / cols)
        throw std::invalid_argument("invalid matrix dimensions");
    return {nullptr, rows * cols * (bits / 8), rows, cols, cols, bits, 0, device, 1};
}

PyObject* host_owner(const View& v) {
    PyObject* base = PyArray_BASE(v.array);
    while (base && PyArray_Check(base)) base = PyArray_BASE(reinterpret_cast<Array*>(base));
    return base;
}

Native host(const Context& s, const View& v, const Descriptor& d, bool write) {
    // Preserve the allocator's pinned flag and AXON's shared access lease.
    // Only whole rows from the same context are eligible for direct DMA.
    PyObject* base = host_owner(v);
    if (base && Py_IS_TYPE(base, &Box<Pinned>::type)) {
        const auto& pin = Box<Pinned>::get(base);
        const auto& orig = pin.data.descriptor();
        const auto p = reinterpret_cast<uintptr_t>(v.data);
        const auto q = reinterpret_cast<uintptr_t>(orig.data);
        if (p < q || p - q > orig.bytes || d.bytes > orig.bytes - (p-q))
            throw std::invalid_argument("view outside pinned buffer");
        const auto pitch = orig.columns * (orig.precision / 8);
        if (s == pin.owner && orig.columns == d.columns && orig.precision == d.precision &&
            (p-q) % pitch == 0)
            return pin.data.rows((p-q)/pitch, d.rows);
    }
    return s->ctx.borrow({v.data, d.bytes, d.rows, d.columns, d.columns, d.precision, 0, -1, unsigned(write)});
}

PyObject* new_buffer(const Context& s, const Descriptor& d) {
    return Box<Buffer>::make({s, s->ctx.empty(d)});
}

template<bool pinned, bool zeros = false, bool expression_input = false>
PyObject* allocate(PyObject* obj, PyObject* args, PyObject* kwargs) {
    const auto& s = explicit_cuda(obj);
    Py_ssize_t m, n;
    PyObject* type = Py_None;
    static const char* names[]{"shape", "dtype", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "(nn)|O", const_cast<char**>(names),
                                     &m, &n, &type)) return nullptr;
    int code = NPY_FLOAT32;
    if (type != Py_None) {
        PyArray_Descr* descr{};
        if (!PyArray_DescrConverter(type, &descr)) return nullptr;
        code = PyDataType_ISNOTSWAPPED(descr) ? descr->type_num : NPY_NOTYPE;
        Py_DECREF(descr);
    }
    if (code != NPY_FLOAT32 && code != NPY_FLOAT64) throw TypeError("expected native float32 or float64");
    auto d = layout(m, n, code == NPY_FLOAT32 ? 32 : 64, pinned ? -1 : s->ordinal);
    if constexpr (zeros) return Box<Buffer>::make({s, s->ctx.device_zeros(d)});
    if constexpr (expression_input) return Box<Buffer>::make({s, s->ctx.empty(d), true});
    if (!pinned) return new_buffer(s, d);
    auto storage = s->ctx.empty(d, true);
    auto* data = storage.descriptor().data;
    std::memset(data, 0, d.bytes);
    Ref owner(Box<Pinned>::make({s, std::move(storage)}));
    if (!owner) return nullptr;
    const Index shape[]{m,n};
    Ref array(PyArray_SimpleNewFromData(2, shape, code, data));
    if (!array || PyArray_SetBaseObject(reinterpret_cast<Array*>(array.get()), owner.release()) < 0)
        return nullptr;
    return array.release();
}

void initialized(const Native& v) {
    if (!v.generation()) throw std::invalid_argument("device array has not been written");
}

template<bool create, bool download>
PyObject* transfer(PyObject* self, PyObject* args, PyObject* kwargs) {
    PyObject* x = Py_None;
    static const char* names[]{download ? "out" : "array", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, download ? "|O" : "O",
                                     const_cast<char**>(names), &x)) return nullptr;
    Ref output;
    if constexpr (download) {
        const auto& data = Box<Buffer>::get(self).data;
        initialized(data);
        const auto& d = data.descriptor();
        const Index shape[]{Index(d.rows), Index(d.columns)};
        output.reset(x == Py_None ? PyArray_SimpleNew(2, shape, dtype(d)) : Py_NewRef(x));
        if (!(x = output.get())) return nullptr;
    }
    if (!PyArray_CheckExact(x)) throw TypeError("expected a plain NumPy array");
    const auto code = PyArray_TYPE(reinterpret_cast<Array*>(x));
    if (code != NPY_FLOAT32 && code != NPY_FLOAT64) throw TypeError("expected float32 or float64");
    View v{};
    if (!v.capture(x, code, download)) return nullptr;
    if (v.rank != 2) throw std::invalid_argument("expected a matrix");
    const auto ordinal = create ? explicit_cuda(self)->ordinal : Box<Buffer>::get(self).owner->ordinal;
    const auto d = layout(v.shape[0], v.shape[1], code == NPY_FLOAT32 ? 32 : 64, ordinal);
    if constexpr (create) {
        output.reset(new_buffer(explicit_cuda(self), d));
        if (!(self = output.get())) return nullptr;
    }
    auto& buffer = Box<Buffer>::get(self);
    const auto& orig = buffer.data.descriptor();
    if (orig.rows != d.rows || orig.columns != d.columns || orig.precision != d.precision)
        throw std::invalid_argument("matrix shape or dtype changed");
    auto array = host(buffer.owner, v, d, download);
    {
        WithoutGIL unlocked;
        if (download) buffer.owner->ctx.to_host(buffer.data, array);
        else buffer.owner->ctx.copy(array, buffer.data);
    }
    return output ? output.release() : Py_NewRef(self);
}

PyObject* array_shape(PyObject* obj, void*) {
    const auto& d = Box<Buffer>::get(obj).data.descriptor();
    return Py_BuildValue("(nn)", Py_ssize_t(d.rows), Py_ssize_t(d.columns));
}
PyObject* array_dtype(PyObject* obj, void*) {
    return reinterpret_cast<PyObject*>(PyArray_DescrFromType(dtype(Box<Buffer>::get(obj).data.descriptor())));
}

Native& resident(const Context& s, PyObject* obj) {
    if (!Py_IS_TYPE(obj, &Box<Buffer>::type)) throw TypeError("expected an AXON DeviceArray");
    auto& b = Box<Buffer>::get(obj);
    if (s != b.owner) throw std::invalid_argument("device arrays belong to a different context");
    return b.data;
}

std::vector<Native> operands(const Context& s, PyObject* seq, std::vector<std::size_t>* order = nullptr) {
    Ref tuple(PySequence_Tuple(seq));
    if (!tuple) return {};
    std::vector<Native> inputs;
    const auto count = PyTuple_GET_SIZE(tuple.get());
    if (count < 2) throw std::invalid_argument("at least two matrices are required");
    PyObject* shared = nullptr;
    std::size_t index = 0;
    for (Py_ssize_t i=0; i<count; ++i) {
        auto* item = PyTuple_GET_ITEM(tuple.get(), i);
        if (item == shared) {
            order->push_back(index);
            continue;
        }
        const auto& data = resident(s, item);
        if (order) {
            if (Box<Buffer>::get(item).expression_input) {
                if (shared) throw std::invalid_argument("only one shared expression input is supported");
                shared = item;
                index = inputs.size();
            }
            order->push_back(inputs.size());
        }
        inputs.push_back(data);
    }
    return inputs;
}

void compatible(const Native& v, const Descriptor& d) {
    const auto& x = v.descriptor();
    if (x.rows != d.rows || x.columns != d.columns || x.precision != d.precision)
        throw std::invalid_argument("device matrix shape or dtype mismatch");
}
void disjoint(const std::vector<Native>& inputs, const Native& out) {
    for (const auto& v : inputs)
        if (v.descriptor().data == out.descriptor().data)
            throw std::invalid_argument("device output overlaps input");
}

// Row plans hold their own native leases, use fixed addresses and never
// accept replacement buffers. copy_from can change values between calls.
PyObject* prepare_row(PyObject* obj, PyObject* args, PyObject* kwargs) {
    const auto& session = explicit_cuda(obj);
    const char* name;
    PyObject *a, *mask = Py_None, *values = Py_None, *out = Py_None;
    int flags = 0, replay = 0;
    double scale = 1;
    static const char* names[]{"op", "a", "mask", "values", "out", "scale", "replay", "_flags", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "sO|OOOdpi:_prepare_row", const_cast<char**>(names),
                                     &name, &a, &mask, &values, &out, &scale, &replay, &flags)) return nullptr;
    std::vector<Native> inputs{resident(session, a)};
    const auto x = inputs[0].descriptor();
    auto m = x.columns, n = x.rows;
    OperatorNode node{AXON_OP_TRANSPOSE, 1, 0, UINT64_MAX, UINT64_MAX, 1e-5, scale};
    if (std::string_view(name) == "masked_pool") {
        inputs.push_back(resident(session, mask));
        inputs.push_back(resident(session, values));
        node.op = AXON_OP_MASKED_POOL;
        node.b = 1;
        node.c = 2;
        m = x.rows;
        n = inputs[2].descriptor().columns;
    } else if (std::string_view(name) != "transpose" || mask != Py_None || values != Py_None || scale != 1) {
        throw std::invalid_argument("invalid resident row operation");
    }
    auto d = layout(m, n, x.precision, session->ordinal);
    Ref output(out == Py_None ? new_buffer(session, d) : Py_NewRef(out));
    if (!output) return nullptr;
    auto& dest = resident(session, output.get());
    compatible(dest, d);
    disjoint(inputs, dest);
    auto plan = session->ctx.prepare_operators({&node, 1}, inputs, dest, replay, unsigned(flags));
    return Box<Row>::make({session, std::move(inputs), std::move(output), std::move(plan)});
}

PyObject* prepare_linear(PyObject* obj, PyObject* args, PyObject* kwargs) {
    const auto& session = explicit_cuda(obj);
    PyObject *x, *weight, *bias = Py_None, *out = Py_None;
    int flags = 0, replay = 0, materialized = 0;
    static const char* names[]{"x", "weight", "bias", "out", "replay", "_flags", "_pretransposed", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|OO$pip:_prepare_linear", const_cast<char**>(names),
                                     &x, &weight, &bias, &out, &replay, &flags, &materialized)) return nullptr;
    std::vector<Native> inputs{resident(session, x), resident(session, weight)};
    const auto a = inputs[0].descriptor(), w = inputs[1].descriptor();
    // The fixed-weight benchmark may materialize W.T once and reuse it.
    const auto columns = materialized ? w.columns : w.rows;
    if (a.columns != (materialized ? w.rows : w.columns) || a.precision != w.precision)
        throw std::invalid_argument("expected X[M,K] and W[N,K] of the same precision");
    if (bias != Py_None) {
        inputs.push_back(resident(session, bias));
        const auto& b = inputs.back().descriptor();
        if (b.precision != a.precision || b.rows != 1 || b.columns != columns)
            throw std::invalid_argument("expected same-precision bias[1,N]");
    }
    auto d = layout(a.rows, columns, a.precision, session->ordinal);
    Ref output(out == Py_None ? new_buffer(session, d) : Py_NewRef(out));
    if (!output) return nullptr;
    auto& dest = resident(session, output.get());
    compatible(dest, d);
    disjoint(inputs, dest);
    const auto offset = inputs.size();
    const auto rhs = materialized ? std::size_t{1} : offset;
    const OperatorNode nodes[]{
        {AXON_OP_TRANSPOSE,1,1,UINT64_MAX,UINT64_MAX,1e-5,1},
        {AXON_OP_BATCH_MATMUL,1,0,rhs,UINT64_MAX,1e-5,1},
        {AXON_OP_ADD_BIAS,1,offset+(materialized ? 0 : 1),2,UINT64_MAX,1e-5,1}
    };
    const auto skip = materialized ? std::size_t{1} : 0;
    auto plan = session->ctx.prepare_operators({nodes+skip,offset-skip},inputs,dest,replay,unsigned(flags));
    return Box<Row>::make({session, std::move(inputs), std::move(output), std::move(plan)});
}

PyObject* run_row(PyObject* obj, PyObject* args, PyObject* kwargs) {
    static const char* names[]{nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, ":execute", const_cast<char**>(names))) return nullptr;
    auto& bound = Box<Row>::get(obj);
    {
        WithoutGIL unlocked;
        bound.plan.execute();
    }
    return Py_NewRef(bound.out.get());
}

template<class T>
PyObject* prepare(PyObject* obj, PyObject* args, PyObject* kwargs) {
    const auto& s = explicit_cuda(obj);
    std::vector<Native> inputs;
    std::vector<std::size_t> order;
    PyObject *a, *b, *out = Py_None;
    ArrayGraphMode mode{};
    int flags = 0;
    if constexpr (std::is_same_v<T, Matrix>) {
        static const char* names[]{"a", "b", "out", "_flags", nullptr};
        if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|O$i:prepare_matmul", const_cast<char**>(names),
                                         &a, &b, &out, &flags)) return nullptr;
        inputs = {resident(s, a), resident(s, b)};
        order = {0, 1};
    } else {
        static const char* names[]{"inputs", "out", "_mode", nullptr};
        const char* requested = nullptr;
        if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|O$s:graph", const_cast<char**>(names),
                                         &a, &out, &requested)) return nullptr;
        mode = s->ctx.graph_mode();
        if (requested) {
            const std::string_view name(requested);
            if (name == "staged") mode = ArrayGraphMode::staged;
            else if (name == "chained") mode = ArrayGraphMode::chained;
            else if (name == "replay") mode = ArrayGraphMode::replay;
            else throw std::invalid_argument("expected staged, chained or replay graph mode");
        }
        inputs = operands(s, a, &order);
        if (inputs.empty()) return nullptr;
    }
    const auto& first = inputs.front().descriptor();
    auto k = first.columns;
    std::vector<task::ArrayNode> nodes;
    for (std::size_t i=1; i<order.size(); ++i) {
        const auto& rhs = inputs[order[i]].descriptor();
        if (k != rhs.rows || first.precision != rhs.precision)
            throw std::invalid_argument("incompatible matrix dimensions or dtype");
        if constexpr (std::is_same_v<T, Chain>) {
            auto op = numeric_options(AXON_NUMERIC_MATMUL, first.precision, rhs.columns);
            op.m = first.rows;
            op.k = k;
            using Value = task::GraphValue;
            nodes.push_back({op, i == 1 ? Value::input(0) : Value::node(i-2), Value::input(order[i])});
        }
        k = rhs.columns;
    }
    auto d = layout(first.rows, k, first.precision, s->ordinal);
    Ref output(out == Py_None ? new_buffer(s, d) : Py_NewRef(out));
    if (!output) return nullptr;
    auto& dest = resident(s, output.get());
    compatible(dest, d);
    disjoint(inputs, dest);
    auto plan = [&] {
        if constexpr (std::is_same_v<T, Matrix>)
            return s->ctx.prepare_matmul(inputs[0], inputs[1], dest, unsigned(flags));
        else return task::ArrayGraphPlan(s->ctx, nodes, inputs, dest, 1, false, mode);
    }();
    return Box<T>::make({s, std::move(inputs), std::move(output), std::move(plan)});
}

template<class T>
PyObject* execute(PyObject* obj, PyObject* args, PyObject* kwargs) {
    auto& bound = Box<T>::get(obj);
    PyObject *seq = Py_None, *out = Py_None;
    static const char* names[]{"inputs", "out", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|OO:execute", const_cast<char**>(names),
                                     &seq, &out)) return nullptr;
    // Rebinding is per invocation. Validate all substitutions before dispatch.
    std::vector<Native> replacements;
    if (seq != Py_None) {
        replacements = operands(bound.owner, seq);
        if (replacements.empty()) return nullptr;
        if (replacements.size() != bound.inputs.size()) throw std::invalid_argument("wrong operand count");
        for (std::size_t i=0; i<replacements.size(); ++i)
            compatible(replacements[i], bound.inputs[i].descriptor());
    }
    const auto& inputs = seq == Py_None ? bound.inputs : replacements;
    if (out == Py_None) out = bound.out.get();
    auto& dest = resident(bound.owner, out);
    compatible(dest, Box<Buffer>::get(bound.out.get()).data.descriptor());
    disjoint(inputs, dest);
    for (const auto& v : inputs) initialized(v);
    int status;
    {
        WithoutGIL unlocked;
        if constexpr (std::is_same_v<T, Matrix>)
            status = bound.plan.try_execute(inputs[0], inputs[1], dest);
        else status = bound.plan.try_execute(inputs, dest);
    }
    return status ? failure(status) : Py_NewRef(out);
}

template<class T>
PyObject* result(PyObject* obj, void*) { return Py_NewRef(Box<T>::get(obj).out.get()); }

// Reuse a single binding and one GIL transition. Completion and publication
// remain per invocation, exactly as for execute(). Only the last result lives.
template<class T>
PyObject* execute_many(PyObject* obj, PyObject* args, PyObject* kwargs) {
    static const char* names[]{"count", nullptr};
    PyObject* number;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O:execute_many", const_cast<char**>(names), &number))
        return nullptr;
    if (!PyLong_CheckExact(number)) throw TypeError("expected a positive integer count");
    auto remaining = PyLong_AsSsize_t(number);
    if (PyErr_Occurred()) return nullptr;
    if (remaining <= 0) throw std::invalid_argument("expected a positive count");
    auto& bound = Box<T>::get(obj);
    for (const auto& v : bound.inputs) initialized(v);
    auto& dest = Box<Buffer>::get(bound.out.get()).data;
    int status = 0;
    {
        WithoutGIL unlocked;
        while (remaining-- && !status) {
            if constexpr (std::is_same_v<T, Row>) bound.plan.execute();
            else if constexpr (std::is_same_v<T, Matrix>)
                status = bound.plan.try_execute(bound.inputs[0], bound.inputs[1], dest);
            else status = bound.plan.try_execute(bound.inputs, dest);
        }
    }
    return status ? failure(status) : Py_NewRef(bound.out.get());
}

template<class T>
PyObject* report(PyObject* obj, PyObject* args, PyObject* kwargs) {
    static const char* names[]{nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, ":diagnostics", const_cast<char**>(names))) return nullptr;
    const auto& s = Box<T>::get(obj);
    if constexpr (std::is_same_v<T, Context>)
        return PyUnicode_FromString(s->exchanges.append(s->ctx.diagnostics()).c_str());
    else if constexpr (std::is_same_v<T, Chain>)
        return PyUnicode_FromString(s.exchanges.append(s.plan.diagnostics()).c_str());
    else return PyUnicode_FromString(s.plan.diagnostics().c_str());
}

#include "python_exchange.inc"
#include "python_transfer.inc"

template<class T>
int register_plan(PyObject* module, const char* name) {
    static PyMethodDef methods[]{
        method<execute<T>>("execute", "Run with bound or replacement device operands and return out."),
        method<execute_many<T>>("execute_many", "Repeat bound execution synchronously and return the final output."),
        method<report<T>>("diagnostics", "Execution counters as JSON."),
        std::is_same_v<T, Chain> ? method<exchange>("_exchange", "Submit a complete host round trip.") : PyMethodDef{},
        std::is_same_v<T, Chain> ? method<prepare_transfer>("_prepare_transfer", "Reserve a bounded host transfer.") : PyMethodDef{},
        std::is_same_v<T, Chain> ? method<run_transfer>("_transfer", "Exchange via prepared host transfer.") : PyMethodDef{}, {}
    };
    static PyGetSetDef props[]{{"out", result<T>, nullptr, "Bound device output.", nullptr}, {}};
    return Box<T>::add(module, name, methods, props);
}

#ifdef AXON_PY_CUDA_BATCH
#include "python_cuda_batch.inc"
#endif

int add(PyObject* module) {
    static PyMethodDef factory[]{method<create_context>("_device_context", "Create a shared CUDA context."), {}};
    static PyMethodDef methods[]{
        method<allocate<false>>("empty", "Reserve an uninitialized device matrix."),
        method<allocate<false,false,true>>("_expression_input", "Reserve one repeated expression argument."),
        method<allocate<false,true>>("_zeros", "Allocate a zeroed resident matrix for calibration."),
        method<allocate<true>>("pinned", "Create a zeroed, pinned NumPy matrix."),
        method<transfer<true,false>>("upload", "Copy a NumPy matrix to a new device array."),
        method<prepare_row>("_prepare_row", "Bind a resident operator."),
        method<prepare_linear>("_prepare_linear", "Bind X times transposed weight and optional column bias."),
        method<prepare<Matrix>>("prepare_matmul", "Bind two resident matrices."),
        method<prepare<Chain>>("graph", "Compile a left-to-right device matrix chain."),
#ifdef AXON_PY_CUDA_BATCH
        method<prepare_pipeline>("prepare_gemm_pipeline", "Prepare FP32 batches with a private copy of B."),
#endif
        method<report<Context>>("diagnostics", "Context transfers and memory usage as JSON."), {}
    };
    static PyMethodDef transfers[]{
        method<transfer<false,false>>("copy_from", "Replace device contents from a NumPy matrix."),
        method<transfer<false,true>>("to_host", "Copy to NumPy, optionally into out."), {}
    };
    static PyGetSetDef props[]{
        {"shape", array_shape, nullptr, "Matrix dimensions.", nullptr},
        {"dtype", array_dtype, nullptr, "NumPy dtype.", nullptr}, {}
    };
    static PyMethodDef rows[]{
        method<run_row>("execute", "Run a fixed CUDA operator and return its output."),
        method<execute_many<Row>>("execute_many", "Repeat bound execution synchronously and return the final output."),
        method<report<Row>>("diagnostics", "Kernel and workspace diagnostics."), {}
    };
    static PyGetSetDef row_props[]{{"out", result<Row>, nullptr, "Bound device output.", nullptr}, {}};
#ifdef AXON_PY_CUDA_BATCH
    if (add_pipeline(module) < 0) return -1;
#endif
    if (Box<Row>::add(module, "axon.DeviceOperator", rows, row_props) < 0 ||
        Box<Context>::add(module, "axon.DeviceContext", methods) < 0 ||
        Box<Pinned>::add(module, "axon._PinnedLease", nullptr) < 0 ||
        Box<Buffer>::add(module, "axon.DeviceArray", transfers, props) < 0 ||
        register_plan<Matrix>(module, "axon.DevicePlan") < 0 ||
        register_plan<Chain>(module, "axon.DeviceGraph") < 0) return -1;
    return PyModule_AddFunctions(module, factory);
}
} // namespace py_device

int register_device(PyObject* module) { return py_device::add(module); }

struct DeviceStep {
    axon::Array a, b, out;
    ArrayPlan plan;

    static DeviceStep prepare(const Product& p, bool tune, std::uint64_t calls,
                              PyObject* context, bool reuse_only) {
        using namespace py_device;
        Context s;
        if (context == Py_None) s = std::make_shared<Session>(tune, calls);
        else {
            if (!Py_IS_TYPE(context, &Box<Context>::type)) throw TypeError("expected a device context");
            s = Box<Context>::get(context);
            if (s->tune != tune || (tune && s->expected != calls))
                throw std::invalid_argument("wrong device context or expected call count");
        }
        const unsigned bits = p.type == NPY_FLOAT32 ? 32 : 64;
        auto a = host(s, p.a, layout(p.m, p.k, bits, -1), false);
        auto b = host(s, p.b, layout(p.k, p.n, bits, -1), false);
        auto out = host(s, p.out, layout(p.m, p.n, bits, -1), true);
        if (tune) {
            auto op = numeric_options(AXON_NUMERIC_MATMUL, bits, p.n);
            op.m = p.m;
            op.k = p.k;
            // Python has already declined a new comparison. An empty cost
            // estimate asks the native selector for verified matches only.
            // A miss binds the CPU fallback without probing CUDA.
            if (reuse_only)
                return {a, b, out, s->ctx.prepare_tuned(op, a, b, out, TuningCosts{},
                                                        false, s->ordinal, s->rounds)};
            return {a, b, out, s->ctx.prepare_tuned(op, a, b, out, false, s->ordinal, s->rounds)};
        }
        return {a, b, out, s->ctx.prepare_matmul(a, b, out)};
    }
};
