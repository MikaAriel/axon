// An explicit CPU-only choice. Each live binding owns a private stripe from
// the user's pool or a NumPy allocation. Snapshots replace the original B
// with an immutable, fully packed copy, so its original owner can be freed.
struct PackedProduct {
    View workspace{};
    axon_numeric_options op{};
    detail::NumericKernel kernel;
    detail::PanelLayout layout;
    bool snapshot{};

    bool bind(Product& p, PyObject* args, const hardware::Profile& hardware) {
        const char* mode;
        PyObject* storage;
        if (!PyTuple_CheckExact(args) || !PyArg_ParseTuple(args, "sO", &mode, &storage)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "invalid packing specification");
            return false;
        }
        snapshot = std::string_view(mode) == "snapshot";
        if ((!snapshot && std::string_view(mode) != "always") || p.b.rank != 2) {
            PyErr_SetString(PyExc_ValueError, "packing requires a shared right matrix and a known mode");
            return false;
        }
        op = numeric_options(AXON_NUMERIC_MATMUL, p.type == NPY_FLOAT32 ? 32 : 64, p.n);
        op.m = p.m;
        op.lda = op.k = p.k;
        op.ldb = p.n;
        const auto packing = snapshot ? detail::PanelMode::snapshot : detail::PanelMode::live;
        kernel = detail::panel_kernel(op, 4, packing);
        if (!kernel.run) {
            PyErr_SetString(PyExc_ValueError, "no SIMD packing kernel for this CPU, shape or precision");
            return false;
        }
        layout = detail::panel_layout(op, hardware.l1d_bytes, hardware.l2_bytes, packing);
        if (!workspace.capture(storage, p.type, true)) return false;
        const auto unit = op.precision / 8;
        if (workspace.count * unit < layout.bytes(op) || workspace.overlaps(p.a, unit) ||
            workspace.overlaps(p.b, unit) || workspace.overlaps(p.out, unit)) {
            PyErr_SetString(PyExc_ValueError, "invalid packing buffer capacity or overlap");
            return false;
        }
        layout.buffer = workspace.data;
        if (snapshot) {
            if (p.type == NPY_FLOAT32) layout.snapshot(op, static_cast<float*>(p.b.data));
            else layout.snapshot(op, static_cast<double*>(p.b.data));
            p.b = workspace;
        }
        return true;
    }
    bool current(int type) const {
        return workspace.current(type) && (snapshot || PyArray_ISWRITEABLE(workspace.array));
    }
    PyObject* diagnostics() const {
        return PyUnicode_FromFormat(
            "{\"provider\":\"axon\",\"reason\":\"explicit\",\"kernel\":\"%s\","
            "\"pack_b\":\"%s\",\"panel_width\":%zu,\"panel_depth\":%zu,"
            "\"workspace_bytes\":%zu,\"packed_bytes\":%zu}",
            kernel.name, snapshot ? "snapshot" : "always", layout.width, layout.depth,
            workspace.count * (op.precision / 8), layout.bytes(op));
    }
};
