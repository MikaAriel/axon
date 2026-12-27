// NumPy complex64/128 storage is interleaved. AXON counts real scalars for
// both sides of the transform, including the half spectrum of a real FFT.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL AXON_PY_ARRAY_API
#include <numpy/arrayobject.h>
#include <axon/runtime.hpp>
#include "python_graph.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <memory>
#include <string_view>
#include <utility>

axon::Runtime& axon_python_runtime(PyObject* module);

namespace {
constexpr std::array<std::string_view, 4> operations{"fft", "ifft", "rfft", "irfft"};
constexpr std::array<std::string_view, 4> providers{"auto", "axon", "openblas", "onemkl"};

struct Buffer {
    PyArrayObject* array;
    int dtype;
    npy_intp length;
    void* data;
    std::size_t scalars;

    bool current() const noexcept {
        return PyArray_NDIM(array) == 1 && PyArray_DIM(array, 0) == length &&
               PyArray_TYPE(array) == dtype && PyArray_ISNOTSWAPPED(array) &&
               PyArray_ISCARRAY_RO(array) && PyArray_DATA(array) == data;
    }

    unsigned offset() const noexcept {
        return static_cast<unsigned>(reinterpret_cast<uintptr_t>(data) % 64);
    }
};

struct State {
    axon::NumericPlan plan;
    Buffer input, output;
    bool running{};  // only accessed while holding the GIL
};

struct FFTPlan {
    PyObject_HEAD
    State* state;
    PyObject* input;
    PyObject* output;
};

int traverse(PyObject* obj, visitproc visit, void* arg) {
    auto* h = reinterpret_cast<FFTPlan*>(obj);
    Py_VISIT(Py_TYPE(obj));
    Py_VISIT(h->input);
    Py_VISIT(h->output);
    return 0;
}

int clear(PyObject* obj) {
    auto* h = reinterpret_cast<FFTPlan*>(obj);
    delete std::exchange(h->state, nullptr);
    Py_CLEAR(h->input);
    Py_CLEAR(h->output);
    return 0;
}

void destroy(PyObject* obj) {
    PyObject_GC_UnTrack(obj);
    clear(obj);
    auto* type = Py_TYPE(obj);
    type->tp_free(obj);
    Py_DECREF(type);
}

bool ready(const void* ptr) {
    const auto& state = *static_cast<const State*>(ptr);
    if (state.running)
        PyErr_SetString(PyExc_BlockingIOError, "FFT plan already executing");
    else if (!state.input.current() || !state.output.current() || !PyArray_ISWRITEABLE(state.output.array))
        PyErr_SetString(PyExc_ValueError, "FFT buffer address, shape, dtype, layout or writeability changed");
    else return true;
    return false;
}

int run(void* ptr) noexcept {
    auto& state = *static_cast<State*>(ptr);
    const auto& a = state.input;
    const auto& out = state.output;
    return state.plan.execute(a.data, a.scalars, nullptr, 0, out.data, out.scalars);
}

PyObject* execute(PyObject* obj, PyObject*) {
    auto* h = reinterpret_cast<FFTPlan*>(obj);
    auto& state = *h->state;
    if (!ready(&state)) return nullptr;
    state.running = true;
    int code;
    Py_BEGIN_ALLOW_THREADS
    code = run(&state);
    Py_END_ALLOW_THREADS
    state.running = false;
    if (code != AXON_OK)
        return PyErr_Format(code == AXON_NUMERIC_BUSY ? PyExc_BlockingIOError : PyExc_RuntimeError,
                            "AXON FFT execution failed (status %d)", code);
    return Py_NewRef(h->output);
}

PyObject* get_output(PyObject* obj, void*) {
    return Py_NewRef(reinterpret_cast<FFTPlan*>(obj)->output);
}
PyObject* get_kernel(PyObject* obj, void*) {
    return PyUnicode_FromString(reinterpret_cast<FFTPlan*>(obj)->state->plan.kernel_name());
}
PyObject* get_provider(PyObject* obj, void*) {
    return PyUnicode_FromString(providers[reinterpret_cast<FFTPlan*>(obj)->state->plan.provider()].data());
}
PyObject* get_op(PyObject* obj, void*) {
    const auto op = reinterpret_cast<FFTPlan*>(obj)->state->plan.options().op;
    return PyUnicode_FromString(operations[op - AXON_NUMERIC_FFT].data());
}
PyObject* get_length(PyObject* obj, void*) {
    return PyLong_FromUnsignedLongLong(reinterpret_cast<FFTPlan*>(obj)->state->plan.options().n);
}

PyObject* prepare(PyObject* cls, PyObject* args, PyObject* keywords) try {
    PyObject *src, *dest = Py_None, *length = Py_None;
    const char *name = "fft", *backend = "axon";
    static const char* names[] = {"a", "out", "op", "provider", "n", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, keywords, "O|O$ssO:prepare_fft", const_cast<char**>(names),
                                     &src, &dest, &name, &backend, &length)) return nullptr;
    const auto op = std::find(operations.begin(), operations.end(), name);
    const auto provider = std::find(providers.begin(), providers.end(), backend);
    if (op == operations.end())
        return PyErr_Format(PyExc_ValueError, "expected op='fft', 'ifft', 'rfft' or 'irfft'");
    if (provider == providers.end() || *provider == "openblas")
        return PyErr_Format(PyExc_ValueError, "expected provider='axon', 'auto' or 'onemkl' for FFT");
    npy_intp requested = 0;
    if (length != Py_None) {
        if (PyBool_Check(length) || !PyIndex_Check(length))
            return PyErr_Format(PyExc_TypeError, "n must be an integer");
        requested = PyNumber_AsSsize_t(length, PyExc_OverflowError);
        if (PyErr_Occurred()) return nullptr;
        if (requested <= 0) return PyErr_Format(PyExc_ValueError, "n must be positive");
    }
    if (!PyArray_CheckExact(src) || (dest != Py_None && !PyArray_CheckExact(dest)))
        return PyErr_Format(PyExc_TypeError, "expected plain NumPy ndarrays");
    auto* a = reinterpret_cast<PyArrayObject*>(src);
    const int dtype = PyArray_TYPE(a);
    const bool rfft = *op == "rfft", irfft = *op == "irfft";
    const bool single = dtype == (rfft ? NPY_FLOAT32 : NPY_COMPLEX64);
    if (!single && dtype != (rfft ? NPY_FLOAT64 : NPY_COMPLEX128))
        return PyErr_Format(PyExc_TypeError, "expected %s input", rfft ? "float32 or float64" : "complex64 or complex128");
    if (PyArray_NDIM(a) != 1 || PyArray_DIM(a, 0) <= 0 || !PyArray_ISNOTSWAPPED(a) || !PyArray_ISCARRAY_RO(a))
        return PyErr_Format(PyExc_ValueError, "expected nonempty aligned 1-D native C-contiguous input");
    const npy_intp count = PyArray_DIM(a, 0);
    const npy_intp unit = single ? sizeof(float) : sizeof(double);
    if (count > PY_SSIZE_T_MAX / PyArray_ITEMSIZE(a))
        return PyErr_Format(PyExc_OverflowError, "FFT input too large");
    const npy_intp n = irfft && count > 1 ? 2 * (count - 1) : count;
    if ((requested && requested != n) || !std::has_single_bit(static_cast<std::size_t>(n)))
        return PyErr_Format(PyExc_ValueError, "FFT length must be a power of two matching the input");
    if (n > PY_SSIZE_T_MAX / (2 * unit))
        return PyErr_Format(PyExc_OverflowError, "FFT length too large");
    npy_intp out_count = rfft ? n / 2 + 1 : n;
    const int out_type = irfft ? (single ? NPY_FLOAT32 : NPY_FLOAT64) : (single ? NPY_COMPLEX64 : NPY_COMPLEX128);
    auto* out = dest == Py_None ? PyArray_SimpleNew(1, &out_count, out_type) : Py_NewRef(dest);
    if (!out) return nullptr;
    std::unique_ptr<PyObject, decltype(&Py_DecRef)> owner(out, Py_DecRef);
    auto* b = reinterpret_cast<PyArrayObject*>(out);
    const Buffer input{a, dtype, count, PyArray_DATA(a), std::size_t(count) * (rfft ? 1 : 2)};
    const Buffer output{b, out_type, out_count, PyArray_DATA(b), std::size_t(out_count) * (irfft ? 1 : 2)};
    if (!input.current() || !output.current() || !PyArray_ISWRITEABLE(b))
        return PyErr_Format(PyExc_ValueError, "expected matching aligned native contiguous 1-D buffers and writable output");
    auto* type = reinterpret_cast<PyTypeObject*>(cls);
    auto* module = PyType_GetModule(type);
    if (!module) return nullptr;
    auto options = axon::numeric_options(AXON_NUMERIC_FFT + unsigned(op - operations.begin()), single ? 32 : 64, n);
    options.provider = unsigned(provider - providers.begin());
    auto plan = axon_python_runtime(module).prepare_numeric(options, {input.offset(), 64, output.offset()});
    if (plan.validate(input.data, input.scalars, nullptr, 0, output.data, output.scalars) != AXON_OK)
        return PyErr_Format(PyExc_ValueError, "FFT buffers must be valid and disjoint");
    auto state = std::make_unique<State>(State{std::move(plan), input, output});
    auto* obj = type->tp_alloc(type, 0);
    if (!obj) return nullptr;
    auto* h = reinterpret_cast<FFTPlan*>(obj);
    h->input = Py_NewRef(src);
    h->output = owner.release();
    h->state = state.release();
    return obj;
} catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
} catch (const std::exception& error) {
    return PyErr_Format(PyExc_RuntimeError, "%s", error.what());
}

PyMethodDef methods[] = {
    {"execute", execute, METH_NOARGS, "Transform the current input into the bound output and return it."},
    {}
};
PyGetSetDef fields[] = {
    {"out", get_output, nullptr, "Bound output array.", nullptr},
    {"kernel", get_kernel, nullptr, "Selected CPU kernel.", nullptr},
    {"provider", get_provider, nullptr, "Selected numeric provider.", nullptr},
    {"op", get_op, nullptr, "Transform direction and format.", nullptr},
    {"n", get_length, nullptr, "Transform length in samples.", nullptr},
    {}
};
PyMethodDef factory{
    "prepare_fft", reinterpret_cast<PyCFunction>(reinterpret_cast<void(*)()>(prepare)),
    METH_VARARGS | METH_KEYWORDS,
    "prepare_fft(a, out=None, *, op='fft', provider='axon', n=None)\n"
    "Bind 1-D packed NumPy arrays to an out-of-place fft, ifft, rfft or irfft plan.\n"
    "Power-of-two lengths only. No cropping, padding or dtype conversion."
};
} // namespace

AxonPythonStep axon_python_fft_step(PyObject* plan) {
    auto* h = reinterpret_cast<FFTPlan*>(plan);
    return {h->state, &h->state->running, h->output, ready, run};
}

int axon_python_register_fft(PyObject* module, PyObject** fft_type) {
    PyType_Slot slots[] = {
        {Py_tp_dealloc, reinterpret_cast<void*>(destroy)},
        {Py_tp_traverse, reinterpret_cast<void*>(traverse)},
        {Py_tp_clear, reinterpret_cast<void*>(clear)},
        {Py_tp_methods, methods},
        {Py_tp_getset, fields},
        {}
    };
    PyType_Spec spec{"axon.FFTPlan", sizeof(FFTPlan), 0,
        Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC | Py_TPFLAGS_IMMUTABLETYPE |
        Py_TPFLAGS_DISALLOW_INSTANTIATION, slots};
    // The factory retains this module's original heap type even when a caller
    // rebinds axon.FFTPlan. Never cast a replaceable module attribute to a type.
    auto* type = PyType_FromModuleAndSpec(module, &spec, nullptr);
    if (!type) return -1;
    const int added = PyModule_AddObjectRef(module, "FFTPlan", type);
    if (added == 0) *fft_type = Py_NewRef(type);
    auto* name = added == 0 ? PyModule_GetNameObject(module) : nullptr;
    auto* fn = name ? PyCFunction_NewEx(&factory, type, name) : nullptr;
    Py_XDECREF(name);
    Py_DECREF(type);
    if (!fn) return -1;
    const int result = PyModule_AddObject(module, "prepare_fft", fn);
    if (result < 0) Py_DECREF(fn);
    return result;
}
