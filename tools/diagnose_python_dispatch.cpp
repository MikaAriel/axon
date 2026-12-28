// Test-only CPython extension. See diagnose_python_dispatch.py for the build.
// The wheel, including libaxon_math, stays untouched.
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define NPY_TARGET_VERSION NPY_1_22_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <axon/math.h>
#include <chrono>
#include <ctime>
#include <initializer_list>

namespace {

// Match the matmul vectorcall convention. Only the GIL transition differs.
template<bool unlock>
PyObject* empty_call(PyObject*, PyObject* const* args, Py_ssize_t n, PyObject* names) {
    if (n != 2 || !names || PyTuple_GET_SIZE(names) != 1)
        return PyErr_Format(PyExc_TypeError, "expected two operands and one keyword");
    if constexpr (unlock) {
        Py_BEGIN_ALLOW_THREADS
        Py_END_ALLOW_THREADS
    }
    return Py_NewRef(args[2]);
}

// Count ndarray data requests in an isolated, single-threaded diagnostic.
// Forward everything to the original default allocator. Objects retaining our
// capsule keep a valid static allocator after the current handler is restored.
static PyDataMemAllocator base{};
static thread_local unsigned long long requests{}, bytes{};

void* allocate(void*, size_t size) {
    ++requests;
    bytes += size;
    return base.malloc(base.ctx, size);
}
void* zero(void*, size_t count, size_t size) {
    ++requests;
    bytes += count * size;
    return base.calloc(base.ctx, count, size);
}
void* resize(void*, void* ptr, size_t size) {
    ++requests;
    bytes += size;
    return base.realloc(base.ctx, ptr, size);
}
void release(void*, void* ptr, size_t size) {
    base.free(base.ctx, ptr, size);
}

PyDataMem_Handler handler = {"axon_diagnostic", 1, {nullptr, allocate, zero, resize, release}};

PyObject* begin(PyObject*, PyObject*) {
    PyObject* original = PyDataMem_GetHandler();
    if (!original) return nullptr;
    const bool standard = original == PyDataMem_DefaultHandler;
    Py_DECREF(original);
    if (!standard)
        return PyErr_Format(PyExc_RuntimeError, "expected the default NumPy data allocator");
    auto* current = static_cast<PyDataMem_Handler*>(
        PyCapsule_GetPointer(PyDataMem_DefaultHandler, "mem_handler"));
    if (!current) return nullptr;
    if (current->version != 1) return PyErr_Format(PyExc_RuntimeError, "unsupported allocator ABI");
    if (!base.malloc) base = current->allocator;
    PyObject* capsule = PyCapsule_New(&handler, "mem_handler", nullptr);
    if (!capsule) return nullptr;
    PyObject* previous = PyDataMem_SetHandler(capsule);
    Py_DECREF(capsule);
    if (!previous) return nullptr;
    Py_DECREF(previous);
    requests = bytes = 0;
    Py_RETURN_NONE;
}

PyObject* end(PyObject*, PyObject*) {
    PyObject* active = PyDataMem_GetHandler();
    if (!active) return nullptr;
    const auto* current = PyCapsule_GetPointer(active, "mem_handler");
    Py_DECREF(active);
    if (!current) return nullptr;
    if (current != &handler) return PyErr_Format(PyExc_RuntimeError, "no active allocation probe");
    PyObject* previous = PyDataMem_SetHandler(PyDataMem_DefaultHandler);
    if (!previous) return nullptr;
    Py_DECREF(previous);
    return Py_BuildValue("(KK)", requests, bytes);
}

// Bare public AXON math API with one GIL release for the whole loop.
// Require separate owned arrays of the exact two benchmark sizes.
PyObject* kernel(PyObject*, PyObject* args) {
    PyArrayObject *a, *b, *out;
    int iterations;
    if (!PyArg_ParseTuple(args, "O!O!O!i", &PyArray_Type, &a, &PyArray_Type, &b,
                          &PyArray_Type, &out, &iterations)) return nullptr;
    const int dtype = PyArray_TYPE(a);
    for (auto* x : {a, b, out}) {
        if (!PyArray_CheckExact(x) || PyArray_NDIM(x) != 2 || PyArray_TYPE(x) != dtype ||
            !PyArray_CHKFLAGS(x, NPY_ARRAY_OWNDATA) || !PyArray_ISCARRAY_RO(x))
            return PyErr_Format(PyExc_ValueError, "expected owned packed native matrices");
    }
    auto m = PyArray_DIM(a, 0), k = PyArray_DIM(a, 1), n = PyArray_DIM(b, 1);
    if (iterations < 1 || iterations > 4096 || (dtype != NPY_FLOAT32 && dtype != NPY_FLOAT64)
        || a == out || b == out || !PyArray_ISWRITEABLE(out) || PyArray_DIM(b, 0) != k
        || PyArray_DIM(out, 0) != m || PyArray_DIM(out, 1) != n
        || !((m == 256 && k == 3 && n == 1) || (m == 128 && k == 128 && n == 128)))
        return PyErr_Format(PyExc_ValueError, "invalid benchmark matrices or iteration count");
    auto run = [&](auto product, auto scalar) {
        using T = decltype(scalar);
        auto* x = static_cast<T*>(PyArray_DATA(a));
        auto* w = static_cast<T*>(PyArray_DATA(b));
        auto* y = static_cast<T*>(PyArray_DATA(out));
        using namespace std::chrono;
        int status = AXON_OK;
        long long ns;
        timespec before{}, after{};
        Py_BEGIN_ALLOW_THREADS
        const int first = clock_gettime(CLOCK_THREAD_CPUTIME_ID, &before);
        auto start = steady_clock::now();
        for (int i = 0; i < iterations && status == AXON_OK; ++i)
            status = product(m, n, k, x, m*k, k, w, k*n, n, y, m*n, AXON_MATH_KERNEL_AUTO);
        ns = duration_cast<nanoseconds>(steady_clock::now()-start).count();
        const int last = clock_gettime(CLOCK_THREAD_CPUTIME_ID, &after);
        if (first || last) status = AXON_INTERNAL;
        Py_END_ALLOW_THREADS
        if (status != AXON_OK) return PyErr_Format(PyExc_RuntimeError, "math error %d", status);
        const long long cpu = (after.tv_sec-before.tv_sec)*1000000000LL + after.tv_nsec-before.tv_nsec;
        return Py_BuildValue("(LL)", ns, cpu);
    };
    return dtype == NPY_FLOAT32 ? run(axon_math_matmul_f32, 0.0f) : run(axon_math_matmul_f64, 0.0);
}

PyMethodDef methods[] = {
    {"hold", reinterpret_cast<PyCFunction>(reinterpret_cast<void(*)()>(empty_call<false>)),
     METH_FASTCALL | METH_KEYWORDS, nullptr},
    {"unlock", reinterpret_cast<PyCFunction>(reinterpret_cast<void(*)()>(empty_call<true>)),
     METH_FASTCALL | METH_KEYWORDS, nullptr},
    {"begin", begin, METH_NOARGS, nullptr},
    {"end", end, METH_NOARGS, nullptr},
    {"kernel", kernel, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_dispatch_probe", nullptr, -1, methods,
                      nullptr, nullptr, nullptr, nullptr};
} // namespace

PyMODINIT_FUNC PyInit__dispatch_probe() {
    import_array();
    return PyModule_Create(&module);
}
