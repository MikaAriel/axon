// The preparation path owns selection and packing. Execution retains only a
// bound kernel and a stable lease, including when several plans share B.
const hardware::Profile* panel_hardware(PyObject* module, PyObject* context);
hardware::CacheGeometry panel_geometry(PyObject* context, const hardware::Profile& hw);

NumericOptions panel_op(int bits, std::size_t m, std::size_t k, std::size_t n) {
    auto op = numeric_options(AXON_NUMERIC_MATMUL, bits, n);
    op.m = m;
    op.lda = op.k = k;
    op.ldb = n;
    return op;
}

bool panel_dimensions(Py_ssize_t bits, Py_ssize_t m, Py_ssize_t k, Py_ssize_t n) {
    if ((bits != 32 && bits != 64) || m < 1 || k < 1 || n < 1) {
        PyErr_SetString(PyExc_ValueError, "invalid panel dimensions");
        return false;
    }
    const auto limit = PY_SSIZE_T_MAX / (bits / 8);
    if (limit / k < m || limit / n < k || limit / n < m) {
        PyErr_SetString(PyExc_OverflowError, "matrix exceeds array size limits");
        return false;
    }
    return true;
}

PyObject* panel_info(PyObject* module, PyObject* args) try {
    PyObject* context;
    const char* variant;
    Py_ssize_t bits, m, k, n, budget = PY_SSIZE_T_MAX;
    if (!PyArg_ParseTuple(args, "Onnnns|n:_panel_info",
                          &context, &bits, &m, &k, &n, &variant, &budget)) return nullptr;
    if (budget < 0) return PyErr_Format(PyExc_ValueError, "negative panel budget");
    if (!panel_dimensions(bits, m, k, n)) return nullptr;
    const auto* hw = panel_hardware(module, context);
    if (!hw) return nullptr;
    auto op = panel_op(bits, m, k, n);
    const auto choice = detail::select_panel(op, *hw, detail::PanelMode::snapshot, variant, budget,
                                             panel_geometry(context, *hw));
    if (!choice.kernel.run) Py_RETURN_NONE;
    const auto& l = choice.layout;
    return Py_BuildValue("{s:s,s:s,s:I,s:n,s:n,s:n,s:I,s:n,s:n,s:O,s:n,s:n}",
        "variant", choice.variant, "kernel", choice.kernel.name, "rows", unsigned(choice.rows),
        "panel_width", Py_ssize_t(l.width), "panel_depth", Py_ssize_t(l.depth),
        "packed_bytes", Py_ssize_t(l.bytes(op)), "prefetch", unsigned(l.prefetch),
        "stride", Py_ssize_t(l.pitch ? l.pitch : l.width), "padded_stride", Py_ssize_t(l.pitch),
        "conflict", choice.conflict ? Py_True : Py_False,
        "sets_used", Py_ssize_t(choice.sets_used), "lines_per_set", Py_ssize_t(choice.lines_per_set));
} catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
  catch (const std::exception& ex) { return PyErr_Format(PyExc_RuntimeError, "%s", ex.what()); }

bool panel_storage(View& storage, PyObject* obj, int type, const View& input,
                   const NumericOptions& op, detail::PanelLayout& layout) {
    if (!storage.capture(obj, type, true)) return false;
    const auto unit = op.precision / 8;
    if (storage.count * unit < layout.bytes(op) || storage.overlaps(input, unit)) {
        PyErr_SetString(PyExc_ValueError, "invalid packing buffer capacity or overlap");
        return false;
    }
    layout.buffer = storage.data;
    return true;
}

void copy_snapshot(const NumericOptions& op, const detail::PanelLayout& layout, const View& b) {
    if (op.precision == 32) layout.snapshot(op, static_cast<const float*>(b.data));
    else layout.snapshot(op, static_cast<const double*>(b.data));
}

constexpr auto shared_panel_capsule = "axon._SharedPanel";
struct SharedPanel {
    View source{}, workspace{};
    PyObject* weak_source{};
    PyObject* owner{};
    detail::PanelChoice choice{};
    ~SharedPanel() {
        Py_XDECREF(weak_source);
        Py_XDECREF(owner);
    }

    bool valid_for(const View& b, int type) const {
        // Another ndarray can reuse the same address. Require identity at
        // bind time but let the unpacked copy die once only plans remain.
        PyObject* source_obj = PyObject_CallNoArgs(weak_source);
        if (!source_obj) return false;
        const bool same = source_obj == reinterpret_cast<PyObject*>(b.array);
        Py_DECREF(source_obj);
        if (!same || !source.current(type) || PyArray_ISWRITEABLE(source.array) ||
            !workspace.current(type) || PyArray_ISWRITEABLE(workspace.array)) {
            PyErr_SetString(PyExc_ValueError, "shared panel source or storage changed");
            return false;
        }
        return true;
    }
};

PyObject* pack_constant(PyObject* module, PyObject* args) try {
    PyObject *context, *b, *storage;
    const char* variant;
    Py_ssize_t m;
    if (!PyArg_ParseTuple(args, "OOOns:_pack_constant", &context, &b, &storage, &m, &variant))
        return nullptr;
    const int type = PyArray_CheckExact(b) ? PyArray_TYPE(reinterpret_cast<Array*>(b)) : NPY_NOTYPE;
    if (type != NPY_FLOAT32 && type != NPY_FLOAT64)
        return PyErr_Format(PyExc_TypeError, "expected a native floating point matrix");
    auto panel = std::make_unique<SharedPanel>();
    auto& source = panel->source;
    if (!source.capture(b, type)) return nullptr;
    if (source.rank != 2 || PyArray_ISWRITEABLE(source.array))
        return PyErr_Format(PyExc_ValueError, "shared panels require a read-only B matrix");
    const auto bits = type == NPY_FLOAT32 ? 32 : 64;
    if (!panel_dimensions(bits, m, source.shape[0], source.shape[1])) return nullptr;
    const auto* hw = panel_hardware(module, context);
    if (!hw) return nullptr;
    auto op = panel_op(bits, m, source.shape[0], source.shape[1]);
    auto& choice = panel->choice;
    choice = detail::select_panel(op, *hw, detail::PanelMode::snapshot, variant, PY_SSIZE_T_MAX);
    if (!choice.kernel.run) return PyErr_Format(PyExc_ValueError, "unsupported CPU panel variant");
    if (!panel_storage(panel->workspace, storage, type, source, op, choice.layout)) return nullptr;
    panel->weak_source = PyWeakref_NewRef(b, nullptr);
    if (!panel->weak_source) return nullptr;
    panel->owner = Py_NewRef(storage);
    auto* handle = PyCapsule_New(panel.get(), shared_panel_capsule, [](PyObject* obj) {
        delete static_cast<SharedPanel*>(PyCapsule_GetPointer(obj, shared_panel_capsule));
    });
    if (!handle) return nullptr;
    copy_snapshot(op, choice.layout, source);
    PyArray_CLEARFLAGS(panel->workspace.array, NPY_ARRAY_WRITEABLE);
    panel.release();
    return handle;
} catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
  catch (const std::exception& ex) { return PyErr_Format(PyExc_RuntimeError, "%s", ex.what()); }

struct PackedProduct {
    View workspace{};
    axon_numeric_options op{};
    detail::NumericKernel kernel;
    detail::PanelLayout layout;
    const char* variant{};
    unsigned rows{};
    bool snapshot{}, shared{};

    bool bind(Product& p, PyObject* args, const hardware::Profile& hardware) {
        const char *mode, *requested = nullptr;
        PyObject* storage;
        if (!PyTuple_CheckExact(args) || !PyArg_ParseTuple(args, "sO|s", &mode, &storage, &requested)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "invalid packing specification");
            return false;
        }
        shared = std::string_view(mode) == "shared";
        snapshot = shared || std::string_view(mode) == "snapshot";
        if ((!snapshot && std::string_view(mode) != "always") || p.b.rank != 2 || (shared && requested)) {
            PyErr_SetString(PyExc_ValueError, "packing requires a shared right matrix and a known mode");
            return false;
        }
        op = panel_op(p.type == NPY_FLOAT32 ? 32 : 64, p.m, p.k, p.n);
        const auto packing = snapshot ? detail::PanelMode::snapshot : detail::PanelMode::live;
        const SharedPanel* panel = nullptr;
        if (shared) {
            panel = static_cast<SharedPanel*>(PyCapsule_GetPointer(storage, shared_panel_capsule));
            if (!panel || !panel->valid_for(p.b, p.type)) return false;
            requested = panel->choice.variant;
        }
        const auto choice = detail::select_panel(op, hardware, packing, requested ? requested : "default",
                                                 PY_SSIZE_T_MAX);
        if (!choice.kernel.run) {
            PyErr_SetString(PyExc_ValueError, "no SIMD packing kernel for this CPU, shape or precision");
            return false;
        }
        kernel = choice.kernel;
        layout = choice.layout;
        variant = choice.variant;
        rows = choice.rows;
        if (panel) {
            const auto& stored = panel->choice.layout;
            if (layout.width != stored.width || layout.pitch != stored.pitch ||
                layout.bytes(op) != stored.bytes(op)) {
                PyErr_SetString(PyExc_ValueError, "incompatible shared panel layout");
                return false;
            }
            workspace = panel->workspace;
            layout.buffer = workspace.data;
        } else if (!panel_storage(workspace, storage, p.type, p.b, op, layout)) return false;
        const auto unit = op.precision / 8;
        if (workspace.overlaps(p.a, unit) || workspace.overlaps(p.out, unit)) {
            PyErr_SetString(PyExc_ValueError, "invalid packing buffer overlap");
            return false;
        }
        if (snapshot) {
            if (!shared) copy_snapshot(op, layout, p.b);
            p.b = workspace;
        }
        return true;
    }
    bool current(int type) const {
        return workspace.current(type) && (shared ? !PyArray_ISWRITEABLE(workspace.array)
                                                  : snapshot || PyArray_ISWRITEABLE(workspace.array));
    }
    PyObject* diagnostics() const {
        return PyUnicode_FromFormat(
            "{\"provider\":\"axon\",\"reason\":\"explicit\",\"kernel\":\"%s\","
            "\"pack_b\":\"%s\",\"panel_width\":%zu,\"panel_depth\":%zu,"
            "\"workspace_bytes\":%zu,\"packed_bytes\":%zu,\"variant\":\"%s\","
            "\"rows\":%u,\"prefetch\":%u,\"stride\":%zu,\"padded_stride\":%zu,\"shared\":%s}",
            kernel.name, snapshot ? "snapshot" : "always", layout.width, layout.depth,
            workspace.count * (op.precision / 8), layout.bytes(op), variant, rows,
            unsigned(layout.prefetch), layout.pitch ? layout.pitch : layout.width,
            layout.pitch, shared ? "true" : "false");
    }
};
