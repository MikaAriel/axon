// Private CPU preparation state. Only the GIL-protected preparation path
// touches the LRU. A NumericPlan owns immutable bindings, never user arrays.
struct CpuRuntime {
    struct Key {
        std::array<Index, 3> a, b;
        int a_rank, b_rank, out_rank, type, rounding;
        unsigned provider, lhs, rhs, dest;
        std::uint64_t calls;
        std::array<unsigned char, sizeof(cpu_set_t)> affinity{};
        std::string environment;
        bool operator==(const Key&) const = default;
    };
    using File = detail::NumericFileStamp;
    struct Entry {
        Key key;
        NumericPlan plan;
        std::vector<File> files;
    };
    std::unique_ptr<Runtime> configured;
    std::size_t capacity{};
    std::list<Entry> plans;
    std::optional<hardware::CacheGeometry> panel_geometry;

    NumericPlan get(Module& module, const Product& p, const NumericOptions& op, NumericAlignment offsets,
                    std::uint64_t expected, bool& hit, bool reuse_only) {
        auto& runtime = configured ? *configured : get_runtime(module);
        NumericSelection selection;
        auto prepare = [&] {
            if (reuse_only) return runtime.prepare_numeric(op, offsets, expected, TuningCosts{}, &selection);
            return runtime.prepare_numeric(op, offsets, expected, &selection);
        };
        if (!capacity) return prepare();

        Key key{p.a.shape, p.b.shape, p.a.rank, p.b.rank, p.out.rank, p.type, std::fegetround(),
                op.provider, offsets.a, offsets.b, offsets.out, expected, {}, {}};
        cpu_set_t mask{};
        if (sched_getaffinity(0, sizeof(mask), &mask)) return prepare();
        std::memcpy(key.affinity.data(), &mask, sizeof(mask));
        // Internal calls do not depend on BLAS configuration. Keep their
        // preparation path free of filesystem and environment checks.
        if (op.provider != AXON_NUMERIC_AXON) key.environment = detail::numeric_environment();
        for (auto it = plans.begin(); it != plans.end(); ++it) {
            if (!(key == it->key)) continue;
            if (!std::ranges::all_of(it->files, &File::current)) {
                plans.erase(it);
                break;
            }
            plans.splice(plans.begin(), plans, it);
            hit = true;
            return plans.front().plan;
        }
        auto result = prepare();
        // A cost-gated miss must not suppress a future automatic search.
        if (reuse_only || !selection.reusable) return result;
        Entry entry{std::move(key), result, {}};
        for (auto& path : selection.dependencies) {
            File file{std::move(path)};
            if (stat(file.path.c_str(), &file.stamp)) return result;
            entry.files.push_back(std::move(file));
        }
        plans.push_front(std::move(entry));
        if (plans.size() > capacity) plans.pop_back();
        return result;
    }
};

constexpr auto cpu_capsule = "axon._CpuRuntime";
CpuRuntime* get_cpu_context(PyObject* obj) {
    return static_cast<CpuRuntime*>(PyCapsule_GetPointer(obj, cpu_capsule));
}

PyObject* wrap_context(std::unique_ptr<CpuRuntime> context);

PyObject* make_cpu_context(PyObject*, PyObject* args) try {
    Py_ssize_t capacity, micros, bytes;
    int only, tune, force_search = 0;
    const char* directory;
    PyObject* managed = Py_None;
    if (!PyArg_ParseTuple(args, "nsppnn|Op:_cpu_context", &capacity, &directory, &only, &tune,
                          &micros, &bytes, &managed, &force_search))
        return nullptr;
    if (capacity < 0 || micros < 0 || bytes < 0)
        return PyErr_Format(PyExc_ValueError, "invalid CPU cache or budget");
    auto context = std::make_unique<CpuRuntime>();
    context->capacity = static_cast<std::size_t>(capacity);
    RuntimeOptions options;
    if (managed != Py_None) {
        auto* shared = python_budget(managed);
        if (!shared) return nullptr;
        options.managed_budget = *shared;
    }
    if (options.managed_budget || *directory || only || tune || force_search || micros ||
        std::size_t(bytes) != options.calibration_budget_bytes) {
        options.numeric_only = true;
        options.backend = Parallel::serial;
        options.cache_directory = directory;
        options.cache_only = only;
        options.retune = force_search && !only && !*directory;
        options.tune_kernels = tune;
        options.prepare_budget_us = micros;
        options.calibration_budget_bytes = bytes;
        context->configured = std::make_unique<Runtime>(std::move(options));
        context->configured->initialize();
    }
    return wrap_context(std::move(context));
} catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
  catch (const std::exception& e) { return PyErr_Format(PyExc_RuntimeError, "%s", e.what()); }

PyObject* make_cpu_arena(PyObject*, PyObject* capacity) try {
    const auto slots = PyLong_AsSsize_t(capacity);
    if (PyErr_Occurred()) return nullptr;
    if (slots < 0) return PyErr_Format(PyExc_ValueError, "invalid CPU cache size");
    auto context = std::make_unique<CpuRuntime>();
    context->capacity = static_cast<std::size_t>(slots);
    context->configured = detail::PythonCpuArena::make();
    const auto& plan = context->configured->plan();
    py_device::Ref budget(wrap_budget(context->configured->managed_budget()));
    if (!budget) return nullptr;
    py_device::Ref cpu(wrap_context(std::move(context)));
    if (!cpu) return nullptr;
    return Py_BuildValue("OOK", cpu.get(), budget.get(),
                         static_cast<unsigned long long>(plan.timings.hardware_ns));
} catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
  catch (const std::exception& e) { return PyErr_Format(PyExc_RuntimeError, "%s", e.what()); }

PyObject* wrap_context(std::unique_ptr<CpuRuntime> context) try {
    auto* obj = PyCapsule_New(context.get(), cpu_capsule, [](PyObject* capsule) {
        delete get_cpu_context(capsule);
    });
    if (obj) context.release();
    return obj;
} catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
  catch (const std::exception& e) { return PyErr_Format(PyExc_RuntimeError, "%s", e.what()); }

// Use the same hardware snapshot as the binder. Do not size a fixed pool
// block for the worst-case L2 if the selected stripe is much smaller.
PyObject* packing_width(PyObject* module, PyObject* args) try {
    PyObject* context;
    Py_ssize_t precision, k, n;
    if (!PyArg_ParseTuple(args, "Onnn:_packing_width", &context, &precision, &k, &n)) return nullptr;
    auto* cpu = get_cpu_context(context);
    if (!cpu) return nullptr;
    if ((precision != 32 && precision != 64) || k <= 0 || n <= 0)
        return PyErr_Format(PyExc_ValueError, "invalid packing dimensions");
    const auto& rt = cpu->configured ? *cpu->configured : get_runtime(*static_cast<Module*>(PyModule_GetState(module)));
    const auto& h = rt.plan().hardware;
    auto op = numeric_options(AXON_NUMERIC_MATMUL, precision, n);
    op.k = k;
    return PyLong_FromSize_t(detail::panel_layout(op, h.l1d_bytes, h.l2_bytes, detail::PanelMode::live).width);
} catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
  catch (const std::exception& ex) { return PyErr_Format(PyExc_RuntimeError, "%s", ex.what()); }
