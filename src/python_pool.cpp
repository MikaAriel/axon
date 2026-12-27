#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL AXON_PY_ARRAY_API
#include <numpy/arrayobject.h>

#include <axon/memory/pool.hpp>
#include "python_budget.hpp"

#include <limits>
#include <memory>
#include <stdexcept>

namespace {
using namespace axon::memory;

// The ndarray's base owns the native lease inline. NumPy retains this owner
// through slices and buffer exports even after the Python pool is gone.
struct Lease {
    PyObject_HEAD
    Buffer buffer;
};

struct PythonPool {
    PyObject_HEAD
    Pool pool;
    std::size_t bytes;
    std::size_t slots;
    std::size_t managed_bytes;
};

void release_lease(PyObject* self) {
    std::destroy_at(&reinterpret_cast<Lease*>(self)->buffer);
    PyObject_Del(self);
}

PyTypeObject lease_type = [] {
    PyTypeObject type{};
    type.ob_base = {PyObject_HEAD_INIT(nullptr) 0};
    type.tp_name = "axon._BufferLease";
    type.tp_basicsize = sizeof(Lease);
    type.tp_dealloc = release_lease;
    type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION;
    return type;
}();

void destroy_pool(PyObject* self) {
    std::destroy_at(&reinterpret_cast<PythonPool*>(self)->pool);
    PyObject_Del(self);
}

PyObject* create_pool(PyTypeObject* type, PyObject* args, PyObject* kwargs) try {
    static const char* names[] = {"block_bytes", "slots", "budget_bytes", nullptr};
    Py_ssize_t block, slots;
    PyObject* limit = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "nn|O:BufferPool", const_cast<char**>(names),
                                     &block, &slots, &limit)) return nullptr;
    if (block <= 0 || slots <= 0) {
        PyErr_SetString(PyExc_ValueError, "block_bytes and slots must be positive");
        return nullptr;
    }
    const auto bytes = static_cast<std::size_t>(block);
    const auto count = static_cast<std::size_t>(slots);
    const auto capacity = (bytes + block_alignment - 1) / block_alignment * block_alignment;
    if (count > PY_SSIZE_T_MAX / capacity) {
        PyErr_SetString(PyExc_OverflowError, "AXON pool size overflow");
        return nullptr;
    }
    std::shared_ptr<MemoryBudget> budget;
    if (PyCapsule_CheckExact(limit)) {
        auto* shared = python_budget(limit);
        if (!shared) return nullptr;
        budget = *shared;
    } else if (limit != Py_None) {
        auto n = PyNumber_AsSsize_t(limit, PyExc_OverflowError);
        if (n < 0) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "budget_bytes cannot be negative");
            return nullptr;
        }
        budget = std::make_shared<MemoryBudget>(static_cast<std::size_t>(n));
    } else {
        // A separately created pool may be supplied to a limited Runtime
        // later. Count its native metadata even without an initial limit.
        budget = std::make_shared<MemoryBudget>(std::numeric_limits<std::size_t>::max());
    }
    // These fixed pools cannot grow. Record just this pool's charge while
    // holding the GIL, even when several pools use the same Python budget.
    const auto before = budget->stats().reserved_bytes;
    Pool pool({{capacity, count, count}}, budget);
    const auto managed_bytes = budget->stats().reserved_bytes - before;
    auto* obj = PyObject_New(PythonPool, type);
    if (!obj) return nullptr;
    std::construct_at(&obj->pool, std::move(pool));
    obj->bytes = bytes;
    obj->slots = count;
    obj->managed_bytes = managed_bytes;
    return reinterpret_cast<PyObject*>(obj);
} catch (const std::bad_alloc& e) {
    PyErr_SetString(PyExc_MemoryError, e.what());
    return nullptr;
} catch (const std::exception& e) {
    PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
}

PyObject* empty(PyObject* self, PyObject* args, PyObject* kwargs) try {
    auto& pool = *reinterpret_cast<PythonPool*>(self);
    static const char* names[] = {"shape", "dtype", nullptr};
    PyObject *shape, *dtype = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|O:empty", const_cast<char**>(names),
                                     &shape, &dtype)) return nullptr;
    int type = NPY_FLOAT32;
    if (dtype != Py_None) {
        PyArray_Descr* desc = nullptr;
        if (!PyArray_DescrConverter(dtype, &desc)) return nullptr;
        type = PyDataType_ISNOTSWAPPED(desc) ? desc->type_num : NPY_NOTYPE;
        Py_DECREF(desc);
    }
    if (type != NPY_FLOAT32 && type != NPY_FLOAT64 && type != NPY_INT64 &&
        type != NPY_COMPLEX64 && type != NPY_COMPLEX128) {
        PyErr_SetString(PyExc_TypeError, "expected native float32, float64, int64, complex64 or complex128");
        return nullptr;
    }
    PyArray_Dims dims{};
    if (!PyArray_IntpConverter(shape, &dims)) return nullptr;
    auto release = [](npy_intp* ptr) { PyDimMem_FREE(ptr); };
    std::unique_ptr<npy_intp, decltype(release)> storage(dims.ptr, release);
    if (dims.len < 1 || dims.len > NPY_MAXDIMS) {
        PyErr_SetString(PyExc_ValueError, "expected a non-empty shape");
        return nullptr;
    }
    std::size_t bytes = type == NPY_FLOAT32 ? 4 : type == NPY_COMPLEX128 ? 16 : 8;
    for (int i = 0; i < dims.len; ++i) {
        if (dims.ptr[i] <= 0 || static_cast<std::size_t>(dims.ptr[i]) > pool.bytes / bytes) {
            PyErr_SetString(PyExc_ValueError, "dimensions must be positive and fit in block_bytes");
            return nullptr;
        }
        bytes *= static_cast<std::size_t>(dims.ptr[i]);
    }
    auto block = pool.pool.try_acquire(bytes);
    if (!block) {
        if (block.error() == axon::status::busy)
            PyErr_SetString(PyExc_BlockingIOError, "no free AXON pool slots");
        else
            PyErr_SetString(PyExc_RuntimeError, "AXON pool acquisition failed");
        return nullptr;
    }
    auto* owner = PyObject_New(Lease, &lease_type);
    if (!owner) return nullptr;
    std::construct_at(&owner->buffer, std::move(*block));
    auto* array = PyArray_SimpleNewFromData(dims.len, dims.ptr, type, owner->buffer.bytes().data());
    if (!array) {
        Py_DECREF(owner);
        return nullptr;
    }
    // PyArray_SetBaseObject consumes the reference on success and failure.
    if (PyArray_SetBaseObject(reinterpret_cast<PyArrayObject*>(array),
                              reinterpret_cast<PyObject*>(owner)) < 0) {
        Py_DECREF(array);
        return nullptr;
    }
    return array;
} catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
}

PyObject* stats(PyObject* self, PyObject* args, PyObject* kwargs) try {
    static const char* names[] = {"include_metadata", nullptr};
    int include_metadata = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|$p:stats", const_cast<char**>(names),
                                     &include_metadata)) return nullptr;
    auto& pool = *reinterpret_cast<PythonPool*>(self);
    auto s = pool.pool.stats();
    auto* result = Py_BuildValue("{s:n,s:n,s:n,s:n,s:n,s:n,s:n,s:K,s:K,s:K}",
        "block_bytes", static_cast<Py_ssize_t>(pool.bytes),
        "slots", static_cast<Py_ssize_t>(pool.slots),
        "free_slots", static_cast<Py_ssize_t>(pool.slots - s.in_use_blocks),
        "in_use_blocks", static_cast<Py_ssize_t>(s.in_use_blocks),
        "reserved_bytes", static_cast<Py_ssize_t>(s.reserved_bytes),
        "in_use_bytes", static_cast<Py_ssize_t>(s.in_use_bytes),
        "peak_bytes", static_cast<Py_ssize_t>(s.peak_bytes),
        "hits", static_cast<unsigned long long>(s.hits),
        "misses", static_cast<unsigned long long>(s.misses),
        "growths", static_cast<unsigned long long>(s.growths));
    if (!result || !include_metadata) return result;
    auto* bytes = PyLong_FromSize_t(pool.managed_bytes);
    if (!bytes || PyDict_SetItemString(result, "managed_bytes", bytes) < 0) {
        Py_XDECREF(bytes);
        Py_DECREF(result);
        return nullptr;
    }
    Py_DECREF(bytes);
    return result;
} catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
}

PyMethodDef methods[] = {
    {"empty", reinterpret_cast<PyCFunction>(reinterpret_cast<void(*)(void)>(empty)),
     METH_VARARGS | METH_KEYWORDS,
     "empty(shape, dtype='float32')\n\nBorrow a zeroed, aligned ndarray. Raises BlockingIOError when full."},
    {"stats", reinterpret_cast<PyCFunction>(reinterpret_cast<void(*)(void)>(stats)),
     METH_VARARGS | METH_KEYWORDS, "stats(*, include_metadata=False)\n\nReturn slot and payload statistics. "
     "Set include_metadata to include the total native reservation as managed_bytes."},
    {nullptr, nullptr, 0, nullptr}
};

PyTypeObject pool_type = [] {
    PyTypeObject type{};
    type.ob_base = {PyObject_HEAD_INIT(nullptr) 0};
    type.tp_name = "axon.BufferPool";
    type.tp_basicsize = sizeof(PythonPool);
    type.tp_flags = Py_TPFLAGS_DEFAULT;
    type.tp_doc = "BufferPool(block_bytes, slots, budget_bytes=None)\n\n"
                  "Fixed host blocks. The optional budget includes native pool metadata.";
    type.tp_new = create_pool;
    type.tp_dealloc = destroy_pool;
    type.tp_methods = methods;
    return type;
}();
} // namespace

int axon_python_register_pool(PyObject* module) {
    if (PyType_Ready(&lease_type) < 0 || PyType_Ready(&pool_type) < 0) return -1;
    return PyModule_AddObjectRef(module, "BufferPool", reinterpret_cast<PyObject*>(&pool_type));
}
