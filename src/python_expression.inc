// CPU-only expression calls reuse the exact graph chosen by Runtime.prepare_chain.
// The graph owns the original buffers. Only the per-call Product gets new pointers.
struct ExpressionState {
    struct Input {
        View slot;
        View current{};
    };
    struct Node {
        Step* step;
        Input* left;
        Input* right;
    };
    std::vector<Input> inputs;
    std::vector<Node> nodes;
    std::vector<View> internal;
    View result;
    int type{};
    std::size_t last_snapshot{};
    std::size_t calls{};
};
using Expression = Handle<ExpressionState>;

PyObject* expression_selection(PyObject* self, void*) {
    return Py_NewRef(PyTuple_GET_ITEM(reinterpret_cast<Expression*>(self)->owners, 1));
}

PyObject* expression_result(PyObject* self, void*) {
    return Py_NewRef(reinterpret_cast<PyObject*>(reinterpret_cast<Expression*>(self)->state->result.array));
}

PyObject* expression_stats(PyObject* self, void*) {
    const auto& state = *reinterpret_cast<Expression*>(self)->state;
    return Py_BuildValue("{s:K,s:K}", "calls", static_cast<unsigned long long>(state.calls),
                         "last_snapshot_bytes", static_cast<unsigned long long>(state.last_snapshot));
}

PyGetSetDef expression_properties[] = {
    {"selection", expression_selection, nullptr, "Runtime preparation decision.", nullptr},
    {"_dest", expression_result, nullptr, "Default reusable result.", nullptr},
    {"transfer_stats", expression_stats, nullptr, "Input bytes copied for the last overlapping call.", nullptr},
    {}
};

bool argument(View& view, PyObject* value, int type, const View& expected, bool write) {
    if (!PyArray_CheckExact(value) || PyArray_TYPE(reinterpret_cast<Array*>(value)) != type ||
        !PyArray_ISNOTSWAPPED(reinterpret_cast<Array*>(value))) {
        PyErr_SetString(PyExc_TypeError, "expected a plain NumPy array with the prepared dtype");
        return false;
    }
    if (!view.capture(value, type, write)) return false;
    if (view.rank == 2 && view.shape == expected.shape) return true;
    PyErr_SetString(PyExc_ValueError, "incompatible matrix shape");
    return false;
}

// Keep one kernel selection across all rows. End the last window exactly
// at rows, even if it repeats some rows. Inputs aliasing output have already
// been snapshotted. A short tail plan could switch from fused to scalar.
int run_tiles(const ExpressionState& state, const View& dest, std::size_t unit) noexcept {
    const auto* tile = state.nodes.data();
    const auto width = tile[0].step->product.m;
    const auto rows = std::size_t(dest.shape[0]);
    auto* src = static_cast<unsigned char*>(tile[0].left->current.data);
    auto* out = static_cast<unsigned char*>(dest.data);
    const auto last = rows - width;
    for (std::size_t row = 0;; row = std::min(row + width, last)) {
        Product first = tile[0].step->product;
        Product second = tile[1].step->product;
        first.a.data = src + row * first.k * unit;
        second.out.data = out + row * second.n * unit;
        if (tile[0].right) first.b.data = tile[0].right->current.data;
        if (tile[1].right) second.b.data = tile[1].right->current.data;
        if (int status = tile[0].step->run_cpu(first)) return status;
        if (int status = tile[1].step->run_cpu(second)) return status;
        if (row == last) break;
    }
    return AXON_OK;
}

template<bool Tiled>
PyObject* expression_call(PyObject* self, PyObject* const* args, std::size_t nargsf, PyObject* names) {
    auto& state = *reinterpret_cast<Expression*>(self)->state;
    const auto n = PyVectorcall_NARGS(nargsf);
    const auto keys = names ? PyTuple_GET_SIZE(names) : 0;
    if (keys && (keys != 1 || PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(names, 0), "out")))
        return PyErr_Format(PyExc_TypeError, "only out= is supported");
    if (std::size_t(n) != state.inputs.size())
        return PyErr_Format(PyExc_ValueError, "supply all nonconstant arguments in parameter order");
    auto* out = keys && args[n] != Py_None ? args[n] : reinterpret_cast<PyObject*>(state.result.array);
    // A concurrent invocation must fail before it can change the source table.
    if (state.nodes.front().step->running)
        return PyErr_Format(PyExc_RuntimeError, "prepared expression is already in use");
    for (auto& node : state.nodes)
        if (!ready(*node.step)) return nullptr;
    if constexpr (Tiled) {
        if (!state.internal.front().current(state.type) || !state.result.current(state.type) ||
            !PyArray_ISWRITEABLE(state.result.array))
            return PyErr_Format(PyExc_ValueError, "tile storage changed");
    }
    View dest{};
    if (!argument(dest, out, state.type, state.result, true)) return nullptr;
    const auto unit = std::size_t(PyArray_ITEMSIZE(dest.array));
    // The public plan exposes only its result. Reject aliases with private
    // graph storage even when constructing a binding from Python directly.
    for (const auto& v : state.internal)
        if (dest.overlaps(v, unit))
            return PyErr_Format(PyExc_ValueError, "output overlaps internal storage");
    struct Clear {
        ExpressionState& state;
        ~Clear() { for (auto& input : state.inputs) input.current = {}; }
    } clear{state};
    for (std::size_t i = 0; i < state.inputs.size(); ++i) {
        auto& input = state.inputs[i];
        if (!argument(input.current, args[i], state.type, input.slot, false)) return nullptr;
        for (const auto& v : state.internal)
            if (input.current.overlaps(v, unit))
                return PyErr_Format(PyExc_ValueError, "input overlaps internal storage");
    }
    std::size_t snapshot = 0;
    // Preserve exact and partial output aliases without allocating in the loop.
    for (auto& input : state.inputs) {
        if (input.current.overlaps(dest, unit)) {
            if (!PyArray_ISWRITEABLE(input.slot.array))
                return PyErr_Format(PyExc_ValueError, "input slot became read-only");
            const auto bytes = input.current.count * unit;
            std::memcpy(input.slot.data, input.current.data, bytes);
            input.current.data = input.slot.data;
            snapshot += bytes;
        }
    }
    // Vectorcall keeps positional and keyword arguments alive until return.
    for (auto& node : state.nodes) node.step->running = true;
    int status = AXON_OK;
    Py_BEGIN_ALLOW_THREADS
    if constexpr (Tiled) {
        status = run_tiles(state, dest, unit);
    } else {
        for (const auto& node : state.nodes) {
            Product op = node.step->product;
            if (node.left) op.a.data = node.left->current.data;
            if (node.right) op.b.data = node.right->current.data;
            if (&node == &state.nodes.back()) op.out.data = dest.data;
            if ((status = node.step->run_cpu(op)) != AXON_OK) break;
        }
    }
    Py_END_ALLOW_THREADS
    for (auto& node : state.nodes) node.step->running = false;
    if (status) return failure(status);
    ++state.calls;
    state.last_snapshot = snapshot;
    return Py_NewRef(out);
}

// Validate full spans separately from the two prefix views held by each
// pair. The full input slot is also the snapshot for a partial output alias.
bool bind_tile_views(ExpressionState& state, PyObject* source, PyObject* output) {
    auto& src = state.internal.front();
    auto& out = state.result;
    if (!src.capture(source, state.type, true) || !out.capture(output, state.type, true))
        return false;
    const auto& nodes = state.nodes;
    const auto& first = nodes[0].step->product;
    const auto& second = nodes[1].step->product;
    const auto rows = std::size_t(src.shape[0]);
    const std::size_t minimum = first.n == 1 || second.n == 1 ? 8 : 4;
    if (src.rank != 2 || out.rank != 2 || src.shape[0] != out.shape[0] ||
        !first.m || first.m > rows || first.m < std::min(rows, minimum) ||
        first.k != std::size_t(src.shape[1]) || second.n != std::size_t(out.shape[1])) {
        PyErr_SetString(PyExc_ValueError, "invalid tiled expression dimensions");
        return false;
    }
    if (first.type != state.type || first.a.data != src.data || second.out.data != out.data) {
        PyErr_SetString(PyExc_ValueError, "invalid tiled expression views");
        return false;
    }
    return true;
}

// Read the mapping once by identity, never by equality of array contents or addresses.
PyObject* bind_expression(PyObject* module, PyObject* args) try {
    const auto* types = static_cast<Module*>(PyModule_GetState(module));
    PyObject *graph, *variables, *selection, *source = nullptr, *output = nullptr;
    if (!PyArg_ParseTuple(args, "O!O!O!|OO:_bind_expression", types->graph, &graph,
                          &PyTuple_Type, &variables, &PyDict_Type, &selection, &source, &output))
        return nullptr;
    const bool tiled = source != nullptr;
    auto state = std::make_unique<ExpressionState>();
    auto& chain = *reinterpret_cast<Graph*>(graph);
    if (chain.state->timing.deadline_ns)
        return PyErr_Format(PyExc_ValueError, "use a fixed graph for deadlines");
    auto* steps = chain.owners;
    auto& nodes = state->nodes;
    const auto count = PyTuple_GET_SIZE(steps);
    if (tiled && (!output || count != 2))
        return PyErr_Format(PyExc_ValueError, "expected full storage and one pair of plans");
    for (Py_ssize_t i = 0; i < count; ++i) {
        auto* obj = PyTuple_GET_ITEM(steps, i);
        if (reinterpret_cast<PyObject*>(Py_TYPE(obj)) != types->plan)
            return PyErr_Format(PyExc_TypeError, "expected CPU matmul plans");
        auto* step = reinterpret_cast<Plan*>(obj)->state;
        auto& p = step->product;
        if (step->device || step->timing.deadline_ns || p.a.rank != 2 || (p.b.rank != 2 && !step->packed) ||
            (i > 0 && nodes.back().step->product.out.array != p.a.array))
            return PyErr_Format(PyExc_ValueError, "expected a CPU matrix chain");
        if (!ready(*step)) return nullptr;
        if (nodes.empty()) state->internal.push_back(p.a);
        state->internal.push_back(p.b);
        if (step->packed && !step->packed->snapshot) state->internal.push_back(step->packed->workspace);
        if (i + 1 < count) state->internal.push_back(p.out);
        nodes.push_back({step, nullptr, nullptr});
    }
    state->result = nodes.back().step->product.out;
    state->type = nodes.back().step->product.type;
    if (tiled && !bind_tile_views(*state, source, output)) return nullptr;
    auto& inputs = state->inputs;
    const auto n = PyTuple_GET_SIZE(variables);
    if (!n) return PyErr_Format(PyExc_ValueError, "no changing input");
    inputs.reserve(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        auto* array = PyTuple_GET_ITEM(variables, i);
        for (const auto& prev : inputs)
            if (array == reinterpret_cast<PyObject*>(prev.slot.array))
                return PyErr_Format(PyExc_ValueError, "duplicate input binding");
        auto* input = &inputs.emplace_back();
        for (std::size_t j = 0; j < nodes.size(); ++j) {
            auto& node = nodes[j];
            const auto& op = node.step->product;
            const auto& left = tiled && j == 0 ? state->internal.front() : op.a;
            if (array == reinterpret_cast<PyObject*>(op.out.array))
                return PyErr_Format(PyExc_ValueError, "intermediate used as variable");
            if (array == reinterpret_cast<PyObject*>(left.array)) {
                input->slot = left;
                node.left = input;
            }
            if (array == reinterpret_cast<PyObject*>(op.b.array)) {
                if (node.step->packed)
                    return PyErr_Format(PyExc_ValueError, "snapshot cannot be mutable");
                input->slot = op.b;
                node.right = input;
            }
        }
        if (!input->slot.array || !PyArray_ISWRITEABLE(input->slot.array))
            return PyErr_Format(PyExc_ValueError, "missing writable input slot");
        // A snapshot writes into this slot. Distinct ndarray objects can
        // still share their storage, including just part of a fixed weight.
        const auto unit = std::size_t(PyArray_ITEMSIZE(input->slot.array));
        for (const auto& view : state->internal)
            if (view.array != input->slot.array && input->slot.overlaps(view, unit))
                return PyErr_Format(PyExc_ValueError, "input slot overlaps other graph storage");
        if (input->slot.overlaps(state->result, unit))
            return PyErr_Format(PyExc_ValueError, "input slot overlaps graph result");
    }
    if (tiled && !nodes[0].left)
        return PyErr_Format(PyExc_ValueError, "inconsistent tile inputs");
    py_device::Ref owners(tiled ? PyTuple_Pack(4, graph, selection, source, output)
                                : PyTuple_Pack(2, graph, selection));
    if (!owners) return nullptr;
    auto* result = Expression::make(types->expression, owners.get(), std::move(state));
    if (result)
        reinterpret_cast<Expression*>(result)->call = tiled ? expression_call<true> : expression_call<false>;
    return result;
} catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
