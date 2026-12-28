// Included inside py_device. A ticket holds the native pipeline and its Python
// destination until completion. The worker never dereferences NumPy storage.
using Pipeline = axon::experimental::CudaGemmPipeline;
struct BatchPlan {
    std::shared_ptr<Pipeline> pipeline;
    Index m, k, n;
    unsigned slots;
    std::size_t peak, budget;
};

struct PendingBatch {
    std::shared_ptr<Pipeline> pipeline;
    Ref output;
    View view;
    std::uint64_t token{};
    bool waiting{}, published{};

    void discard() noexcept {
        if (!token) return;
        // A submitted ticket is the sole owner of this reservation.
        try {
            WithoutGIL unlocked;
            pipeline->release(token);
        } catch (...) {
            // An invalid reservation cannot be retried by a destructor.
        }
        token = 0;
    }
    ~PendingBatch() { discard(); }
};
using BatchTicket = std::unique_ptr<PendingBatch>;

PyObject* prepare_pipeline(PyObject* obj, PyObject* args, PyObject* kwargs) {
    const auto& session = explicit_cuda(obj);
    static const char* names[]{"rows", "fixed_b", "slots", "budget_bytes", "pinned_budget_bytes", nullptr};
    PyObject *rows, *b, *depth = nullptr, *limit = Py_None, *pin = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|$OOO:prepare_gemm_pipeline",
                                     const_cast<char**>(names), &rows, &b, &depth, &limit, &pin)) return nullptr;
    if ((pin != Py_None && !PyLong_CheckExact(pin)) || !PyLong_CheckExact(rows) || (depth && !PyLong_CheckExact(depth)) ||
        (limit != Py_None && !PyLong_CheckExact(limit)))
        throw TypeError("expected integer rows, slots and budget_bytes");
    const auto m = PyLong_AsSsize_t(rows);
    if (PyErr_Occurred()) return nullptr;
    const auto slots = depth ? PyLong_AsSsize_t(depth) : 2;
    if (PyErr_Occurred()) return nullptr;
    if (m <= 0 || (slots != 1 && slots != 2)) throw std::invalid_argument("invalid rows or slots");
    const auto budget = limit == Py_None ? SIZE_MAX : PyLong_AsSize_t(limit);
    if (PyErr_Occurred()) return nullptr;
    const auto pin_limit = pin == Py_None ? SIZE_MAX : PyLong_AsSize_t(pin);
    if (PyErr_Occurred()) return nullptr;
    View right{};
    if (!right.capture(b, NPY_FLOAT32)) return nullptr;
    if (right.rank != 2) throw std::invalid_argument("expected fixed_b with shape (K,N)");
    const auto k = right.shape[0], n = right.shape[1];
    const auto peak = Pipeline::required_bytes(m, k, n, unsigned(slots));
    if (peak > budget) return PyErr_Format(PyExc_MemoryError, "pipeline memory budget exceeded");
    std::shared_ptr<Pipeline> pipeline;
    try {
        WithoutGIL unlocked;
        pipeline = std::make_shared<Pipeline>(session->ordinal, m, k, n,
            std::span<const float>(static_cast<const float*>(right.data), right.count), unsigned(slots), budget,
            pin_limit, session->ctx.managed_budget());
    } catch (const std::length_error& e) {
        return PyErr_Format(PyExc_MemoryError, "%s", e.what());
    }
    return Box<BatchPlan>::make({std::move(pipeline), m, k, n, unsigned(slots), peak, budget});
}

template<bool async>
PyObject* batch_run(PyObject* obj, PyObject* args, PyObject* kwargs) {
    static const char* names[]{"batch", "out", nullptr};
    PyObject *batch, *out = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|O", const_cast<char**>(names), &batch, &out))
        return nullptr;
    const auto& plan = Box<BatchPlan>::get(obj);
    View a{}, dest{};
    if (!a.capture(batch, NPY_FLOAT32)) return nullptr;
    if (a.rank != 3 || a.shape[1] != plan.m || a.shape[2] != plan.k)
        throw std::invalid_argument("expected FP32 batch with shape (batch, M, K)");
    if (a.count / plan.k > std::size_t(PY_SSIZE_T_MAX) / sizeof(float) / plan.n)
        throw std::invalid_argument("pipeline output too large");
    const Index shape[]{a.shape[0], plan.m, plan.n};
    const auto outputs = a.count / plan.k * plan.n;
    if constexpr (async) {
        if (a.count + outputs > (plan.budget - plan.peak) / sizeof(float))
            return PyErr_Format(PyExc_MemoryError, "pipeline async memory budget exceeded");
    }
    Ref output(out == Py_None ? PyArray_SimpleNew(3, shape, NPY_FLOAT32) : Py_NewRef(out));
    if (!output || !dest.capture(output.get(), NPY_FLOAT32, true)) return nullptr;
    if (dest.rank != 3 || dest.shape[0] != shape[0] || dest.shape[1] != shape[1] ||
        dest.shape[2] != shape[2] || a.overlaps(dest, sizeof(float)))
        throw std::invalid_argument("expected disjoint output with shape (batch, M, N)");
    const std::span<const float> input(static_cast<const float*>(a.data), a.count);
    if constexpr (async) {
        auto task = std::make_unique<PendingBatch>();
        task->pipeline = plan.pipeline;
        task->output = std::move(output);
        task->view = dest;
        {
            WithoutGIL unlocked;
            task->token = plan.pipeline->submit(input);
        }
        return Box<BatchTicket>::make(std::move(task));
    } else {
        {
            WithoutGIL unlocked;
            plan.pipeline->run(input, {static_cast<float*>(dest.data), outputs});
        }
        return output.release();
    }
}

PyObject* batch_wait(PyObject* obj, PyObject* args, PyObject* kwargs) {
    static const char* names[]{nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, ":wait", const_cast<char**>(names))) return nullptr;
    auto& t = *Box<BatchTicket>::get(obj);
    if (t.waiting) return PyErr_Format(PyExc_BlockingIOError, "another caller is waiting");
    if (t.published) return Py_NewRef(t.output.get());
    if (!t.token) throw std::runtime_error("batch failed");
    t.waiting = true;
    try {
        std::span<const float> data;
        using Clock = std::chrono::steady_clock;
        Clock::time_point ready;
        {
            WithoutGIL unlocked;
            data = t.pipeline->wait(t.token);
            ready = Clock::now();
        }
        const auto gil = Clock::now();
        // NumPy metadata may change while the native worker is running. Check
        // it again under the GIL before publishing anything to the destination.
        if (!t.view.current(NPY_FLOAT32) || !PyArray_ISWRITEABLE(t.view.array) || t.view.count != data.size())
            throw std::invalid_argument("output changed before wait");
        const auto copy = Clock::now();
        std::memcpy(t.view.data, data.data(), data.size_bytes());
        const auto published = Clock::now();
        t.pipeline->publish(t.token,
            std::chrono::duration_cast<std::chrono::nanoseconds>(published - copy).count(),
            std::chrono::duration_cast<std::chrono::nanoseconds>(gil - ready).count());
        t.token = 0;
        t.published = true;
    } catch (...) {
        t.discard();
        t.waiting = false;
        throw;
    }
    t.discard();
    t.waiting = false;
    return Py_NewRef(t.output.get());
}

PyObject* batch_done(PyObject* obj, PyObject* args, PyObject* kwargs) {
    static const char* names[]{nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, ":done", const_cast<char**>(names))) return nullptr;
    auto& t = *Box<BatchTicket>::get(obj);
    return PyBool_FromLong(!t.token || (!t.waiting && t.pipeline->done(t.token)));
}

PyObject* batch_discard(PyObject* obj, PyObject* args, PyObject* kwargs) {
    static const char* names[]{nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, ":discard", const_cast<char**>(names))) return nullptr;
    auto& t = *Box<BatchTicket>::get(obj);
    if (t.waiting) return PyErr_Format(PyExc_BlockingIOError, "another caller is waiting");
    if (t.published) throw std::runtime_error("batch already published");
    t.waiting = true;
    t.discard();
    t.waiting = false;
    Py_RETURN_NONE;
}

PyObject* batch_diagnostics(PyObject* obj, PyObject* args, PyObject* kwargs) {
    static const char* names[]{nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, ":diagnostics", const_cast<char**>(names))) return nullptr;
    const auto& p = Box<BatchPlan>::get(obj);
    std::string details;
    {
        WithoutGIL unlocked;
        details = p.pipeline->diagnostics();
    }
    return PyUnicode_FromStringAndSize(details.data(), Py_ssize_t(details.size()));
}

PyObject* reserve_batch(PyObject* obj, PyObject* args, PyObject* kwargs) {
    static const char* names[]{"batch", "pinned_budget_bytes", "transfer", "_transfer", nullptr};
    PyObject *count, *limit = Py_None;
    const char *mode = nullptr, *legacy = nullptr;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|$Oss:reserve_async",
                                     const_cast<char**>(names), &count, &limit, &mode, &legacy)) return nullptr;
    if (mode && legacy) throw std::invalid_argument("supply only one transfer mode");
    if (!PyLong_CheckExact(count) || (limit != Py_None && !PyLong_CheckExact(limit)))
        throw TypeError("expected integer batch and pinned_budget_bytes");
    const auto n = PyLong_AsSize_t(count);
    const auto budget = limit == Py_None ? SIZE_MAX : PyLong_AsSize_t(limit);
    if (PyErr_Occurred()) return nullptr;
    using Mode = Pipeline::TransferMode;
    const auto name = std::string_view(mode ? mode : legacy ? legacy : "events");
    const auto transfer = name == "staged" ? Mode::staged : name == "pinned" ? Mode::pinned :
        name == "events" ? Mode::events : name == "duplex" ? Mode::duplex :
        throw std::invalid_argument("unknown transfer mode");
    const auto& p = Box<BatchPlan>::get(obj);
    try {
        WithoutGIL unlocked;
        p.pipeline->reserve_async(n, budget, transfer);
    } catch (const std::length_error& e) {
        return PyErr_Format(PyExc_MemoryError, "%s", e.what());
    }
    Py_RETURN_NONE;
}

PyObject* update_batch_weights(PyObject* obj, PyObject* args, PyObject* kwargs) {
    static const char* names[]{"values", "offset", "expected_version", nullptr};
    PyObject *values, *offset, *version;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOO:update_weights",
                                     const_cast<char**>(names), &values, &offset, &version)) return nullptr;
    if (!PyLong_CheckExact(offset) || !PyLong_CheckExact(version))
        throw TypeError("expected integer offset and expected_version");
    auto first = PyLong_AsSize_t(offset);
    if (PyErr_Occurred()) return nullptr;
    auto expected = PyLong_AsUnsignedLongLong(version);
    if (PyErr_Occurred()) return nullptr;
    View input{};
    if (!input.capture(values, NPY_FLOAT32)) return nullptr;
    if (input.rank != 1) throw std::invalid_argument("expected a flat weight range");
    const auto& plan = Box<BatchPlan>::get(obj);
    std::uint64_t next;
    {
        WithoutGIL unlocked;
        next = plan.pipeline->update_weights(expected, first,
            {static_cast<const float*>(input.data), input.count});
    }
    return PyLong_FromUnsignedLongLong(next);
}

int add_pipeline(PyObject* module) {
    static PyMethodDef plans[]{
        method<update_batch_weights>("update_weights", "Update idle B by FP32 element offset. Return the next version."),
        method<reserve_batch>("reserve_async", "Reserve private batch storage. transfer='duplex' uses three streams with two slots."),
        method<batch_run<false>>("execute", "Run distinct FP32 matrices and return every result."),
        method<batch_run<true>>("submit", "Snapshot inputs. Only wait() writes out. Drop the ticket to drain and discard."),
        method<batch_diagnostics>("diagnostics", "Fixed pipeline peak and additional async host scratch in bytes."), {}
    };
    static PyMethodDef tickets[]{
        method<batch_wait>("wait", "Wait for completion, publish all results once, and return out."),
        method<batch_discard>("discard", "Drain an unpublished batch and free the slot without updating out."),
        method<batch_done>("done", "Has the worker finished? Call wait() to publish output and check errors."), {}
    };
    if (Box<BatchPlan>::add(module, "axon.CudaGemmPipeline", plans) < 0 ||
        Box<BatchTicket>::add(module, "axon.CudaBatchTicket", tickets) < 0) return -1;
    return 0;
}
