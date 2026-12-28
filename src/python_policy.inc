// Only a user-requested deadline reads the clock. A timeout reports a
// completed, possibly output-producing operation, never an asynchronous abort.
struct PlanTiming {
    using Clock = std::chrono::steady_clock;
    std::uint64_t deadline_ns{}, elapsed_ns{}, misses{};
    Clock::time_point start() const noexcept { return deadline_ns ? Clock::now() : Clock::time_point{}; }
    bool late(Clock::time_point since) noexcept {
        if (!deadline_ns) return false;
        elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-since).count();
        if (elapsed_ns < deadline_ns) return false;
        ++misses;
        return true;
    }
    PyObject* report() const {
        return Py_BuildValue("{s:K,s:K,s:K}", "deadline_us", (unsigned long long)(deadline_ns/1000),
            "last_elapsed_ns", (unsigned long long)elapsed_ns, "misses", (unsigned long long)misses);
    }
    PyObject* timeout() const {
        return PyErr_Format(PyExc_TimeoutError,
            "AXON execution completed late (%llu ns, deadline %llu us); output has been written",
            (unsigned long long)elapsed_ns, (unsigned long long)(deadline_ns/1000));
    }
};

PyObject* wrap_budget(PythonBudget);

PyObject* new_budget(PyObject*, PyObject* arg) try {
    const auto limit = PyLong_AsSsize_t(arg);
    if (PyErr_Occurred()) return nullptr;
    if (limit <= 0 || PyBool_Check(arg))
        return PyErr_Format(PyExc_ValueError, "expected a positive byte limit");
    return wrap_budget(std::make_shared<memory::MemoryBudget>(limit));
} catch (const std::bad_alloc&) { return PyErr_NoMemory(); }

PyObject* wrap_budget(PythonBudget budget) try {
    auto ptr = std::make_unique<PythonBudget>(std::move(budget));
    auto* obj = PyCapsule_New(ptr.get(), python_budget_name, [](PyObject* capsule) {
        delete python_budget(capsule);
    });
    if (obj) ptr.release();
    return obj;
} catch (const std::bad_alloc&) { return PyErr_NoMemory(); }

PyObject* budget_info(PyObject*, PyObject* arg) {
    auto* ptr = python_budget(arg);
    if (!ptr) return nullptr;
    auto b = (*ptr)->stats();
    return Py_BuildValue("{s:K,s:K,s:K,s:K,s:K}",
        "limit_bytes", (unsigned long long)b.limit_bytes,
        "reserved_bytes", (unsigned long long)b.reserved_bytes,
        "peak_bytes", (unsigned long long)b.peak_bytes,
        "failures", (unsigned long long)b.failures,
        "last_shortfall_bytes", (unsigned long long)b.last_shortfall_bytes);
}
