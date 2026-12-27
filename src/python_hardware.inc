// Included inside the anonymous namespace in python.cpp. Do not bring up
// a numeric runtime, a CUDA context or any vendor library just to inspect
// the constraints of the thread preparing a plan.
PyObject* hardware_profile(PyObject*, PyObject*) {
    try {
        hardware::CacheGeometry cache;
        const auto h = hardware::detect(cache);
        const auto key = device::hardware_key(h);
        const auto release = [](PyObject* obj) { Py_DECREF(obj); };
        using Owned = std::unique_ptr<PyObject, decltype(release)>;
        auto cpu_list = [](const std::vector<int>& cpus) -> Owned {
            Owned list(PyList_New(static_cast<Py_ssize_t>(cpus.size())));
            if (!list) return {};
            Py_ssize_t pos = 0;
            for (int id : cpus) {
                auto* number = PyLong_FromLong(id);
                if (!number) return {};
                PyList_SET_ITEM(list.get(), pos++, number);
            }
            return list;
        };
        Owned result(PyDict_New());
        if (!result) return nullptr;
        const auto put = [&](const char* name, PyObject* value) {
            Owned ref(value);
            return ref && PyDict_SetItemString(result.get(), name, ref.get()) == 0;
        };
        const auto text = [](std::string_view value) {
            return PyUnicode_DecodeUTF8(value.data(), static_cast<Py_ssize_t>(value.size()), "replace");
        };
        const auto number = [](std::uint64_t value) { return PyLong_FromUnsignedLongLong(value); };
        auto cpus = cpu_list(h.cpus);
        if (!cpus || PyDict_SetItemString(result.get(), "cpus", cpus.get()) ||
            PyDict_SetItemString(result.get(), "allowed_cpus", cpus.get())) return nullptr;
        Owned nodes(PyList_New(0));
        if (!nodes) return nullptr;
        for (const auto& node : h.numa_nodes) {
            auto allowed = cpu_list(node.cpus);
            if (!allowed) return nullptr;
            Owned entry(Py_BuildValue("{s:i,s:O}", "id", node.id, "cpus", allowed.get()));
            if (!entry || PyList_Append(nodes.get(), entry.get())) return nullptr;
        }
        const auto groups = hardware::core_groups(h);
        Owned cores(PyList_New(0));
        if (!cores) return nullptr;
        for (const auto& group : groups) {
            auto allowed = cpu_list(group.cpus);
            if (!allowed) return nullptr;
            Owned entry(Py_BuildValue("{s:i,s:i,s:i,s:O}", "package_id", group.package_id,
                                      "die_id", group.die_id, "core_id", group.core_id,
                                      "cpus", allowed.get()));
            if (!entry || PyList_Append(cores.get(), entry.get())) return nullptr;
        }
        if (!put("numa_nodes", nodes.release()) ||
            !put("core_groups", cores.release()) ||
            !put("core_count", groups.empty() ? Py_NewRef(Py_None) : number(groups.size())) ||
            !put("arch", text(h.arch)) || !put("machine", text(h.machine)) ||
            !put("model", text(h.model)) || !put("abi", text(h.abi)) ||
            !put("hardware_key", text(key)) ||
            !put("runtime_build", text(device::runtime_build_id())) ||
            !put("math_build", text(axon_math_build_id())) ||
            !put("worker_limit", number(h.worker_limit())) ||
            !put("cpu_quota", h.cpu_quota ? PyFloat_FromDouble(*h.cpu_quota) : Py_NewRef(Py_None)) ||
            !put("memory_limit", h.memory_limit ? number(*h.memory_limit) : Py_NewRef(Py_None)) ||
            !put("physical_memory", number(h.physical_memory)) ||
            !put("realtime_kernel", h.realtime_kernel ? PyBool_FromLong(*h.realtime_kernel) : Py_NewRef(Py_None)) ||
            !put("line_bytes", number(h.line_bytes)) || !put("l1d_bytes", number(h.l1d_bytes)) ||
            !put("l2_bytes", number(h.l2_bytes)) || !put("l3_bytes", number(h.l3_bytes)) ||
            !put("l1d_line_bytes", number(cache.l1d_line_bytes)) ||
            !put("l2_line_bytes", number(cache.l2_line_bytes)) ||
            !put("l3_line_bytes", number(cache.l3_line_bytes)) ||
            !put("l1d_sets", number(cache.l1d_sets)) || !put("l1d_ways", number(cache.l1d_ways)) ||
            !put("l1d_geometry_source", text(hardware::cache_source(cache.l1d_geometry_source))) ||
            !put("hypervisor", PyBool_FromLong(h.hypervisor)) ||
            !put("avx2", PyBool_FromLong(h.avx2)) || !put("fma", PyBool_FromLong(h.fma)) ||
            !put("avx512f", PyBool_FromLong(h.avx512f)) || !put("bmi1", PyBool_FromLong(h.bmi1)) ||
            !put("bmi2", PyBool_FromLong(h.bmi2)) || !put("neon", PyBool_FromLong(h.neon)) ||
            !put("vfp", PyBool_FromLong(h.vfp)) || !put("sve", PyBool_FromLong(h.sve)) ||
            !put("sve2", PyBool_FromLong(h.sve2)) ||
            !put("atomic64_lock_free", PyBool_FromLong(h.atomic64_lock_free))) return nullptr;
        return result.release();
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& error) {
        return PyErr_Format(PyExc_RuntimeError, "%s", error.what());
    }
}
