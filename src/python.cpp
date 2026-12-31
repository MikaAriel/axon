// Python owns the arrays. Only checked, packed native arrays reach an AXON kernel.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <structmember.h>
#define PY_ARRAY_UNIQUE_SYMBOL AXON_PY_ARRAY_API
#include <numpy/arrayobject.h>
#include <axon/runtime.hpp>
#include <axon/workload_trace.hpp>
#include <sstream>
#include <axon/counters.hpp>
#include "panel_policy.hpp"
#include "numeric_reuse.hpp"
#include <axon/device.hpp>
#include <axon/array.hpp>
#include <axon/task/graph.hpp>
#include "array_batch.hpp"
#ifdef AXON_PY_CUDA_BATCH
#include <axon/cuda_pipeline.hpp>
#endif
#include <optional>
#include <cfenv>
#include <cstdlib>
#include <cstring>
#include <list>
#include <sched.h>
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include <chrono>
#include "python_budget.hpp"
#include "python_graph.hpp"
int axon_python_register_pool(PyObject* module);
#ifdef AXON_HAS_INFERENCE
int axon_python_register_inference(PyObject* module);
#endif

namespace axon::detail {
struct PythonCpuArena {
    static std::unique_ptr<Runtime> make() {
        RuntimeOptions options;
        options.numeric_only = true;
        options.backend = Parallel::serial;
        auto runtime = std::make_unique<Runtime>(std::move(options));
        runtime->initialize_impl(true);
        return runtime;
    }
};
}

namespace {
using namespace axon;
using Index = npy_intp;
using Array = PyArrayObject;

// State is local to the module. Heap types are immutable and have no public
// constructor. In particular a user cannot manufacture an unbound plan.
struct Module {
    PyObject* plan;
    PyObject* fft;
    PyObject* graph;
    PyObject* expression;
    PyObject* observer;
    Runtime* runtime;
    bool prepared;
};
constexpr std::array<std::string_view,4> providers{"auto","axon","openblas","onemkl"};

struct View {
    Array* array;
    void* data;
    int rank;
    std::array<Index, 3> shape;
    std::size_t count;

    bool capture(PyObject* obj, int type, bool write = false) {
        // Subclasses may carry semantics (such as masks) outside the buffer.
        if (!PyArray_CheckExact(obj)) {
            PyErr_SetString(PyExc_TypeError, "expected a plain NumPy ndarray");
            return false;
        }
        array = reinterpret_cast<Array*>(obj);
        rank = PyArray_NDIM(array);
        if (rank < 1 || rank > 3 || PyArray_TYPE(array) != type ||
            !PyArray_ISNOTSWAPPED(array) || !PyArray_ISCARRAY_RO(array) ||
            (write && !PyArray_ISWRITEABLE(array))) {
            PyErr_SetString(PyExc_ValueError,
                "expected matching native dtype, aligned C-contiguous storage and writable output");
            return false;
        }
        data = PyArray_DATA(array);
        count = 1;
        // Use checked products for both element and byte extents. The latter
        // must fit NumPy's signed index even on a 32-bit target.
        for (int i = 0; i < rank; ++i) {
            const Index d = PyArray_DIM(array, i);
            if (d < 1 || __builtin_mul_overflow(count, d, &count)) {
                PyErr_SetString(PyExc_ValueError, "invalid or empty array dimensions");
                return false;
            }
            shape[i] = d;
        }
        Index bytes;
        if (!data || __builtin_mul_overflow(count, PyArray_ITEMSIZE(array), &bytes) ||
            std::size_t(bytes) > UINTPTR_MAX - reinterpret_cast<uintptr_t>(data)) {
            PyErr_SetString(PyExc_ValueError, "invalid array storage");
            return false;
        }
        return true;
    }

    // Holding a reference prevents ordinary resizing, but a caller can still
    // reassign shape/dtype, revoke write access or force resize(refcheck=False).
    bool current(int type) const noexcept {
        if (PyArray_DATA(array) != data || PyArray_NDIM(array) != rank ||
            PyArray_TYPE(array) != type || !PyArray_ISNOTSWAPPED(array) ||
            !PyArray_ISCARRAY_RO(array)) return false;
        for (int i = 0; i < rank; ++i)
            if (PyArray_DIM(array, i) != shape[i]) return false;
        return true;
    }

    bool overlaps(const View& other, std::size_t item) const noexcept {
        auto p = reinterpret_cast<uintptr_t>(data);
        auto q = reinterpret_cast<uintptr_t>(other.data);
        return p < q + item * other.count && q < p + item * count;
    }
};

struct Product {
    View a{}, b{}, out{};
    int type{};
    std::size_t m{}, n{}, k{}, calls{};

    // On success the returned reference belongs to the caller. Inputs are
    // borrowed from the Python call until a prepared plan takes ownership.
    PyObject* bind(PyObject* left, PyObject* right, PyObject* dest) {
        type = PyArray_CheckExact(left) ? PyArray_TYPE(reinterpret_cast<Array*>(left)) : NPY_NOTYPE;
        if (type != NPY_FLOAT32 && type != NPY_FLOAT64) {
            PyErr_SetString(PyExc_TypeError, "expected float32 or float64 NumPy arrays");
            return nullptr;
        }
        if (!a.capture(left, type) || !b.capture(right, type)) return nullptr;
        const bool stacked = a.rank == 3, vector = b.rank == 1;
        if (a.rank < 2 || (b.rank == 3 && (!stacked || a.shape[0] != b.shape[0])) ||
            a.shape[a.rank-1] != b.shape[b.rank == 3 ? 1 : 0]) {
            PyErr_SetString(PyExc_ValueError, "incompatible matrix or batch dimensions");
            return nullptr;
        }
        // Collapse a shared right operand to a single taller matrix. Independent
        // pairs keep their own rows and pointers, still with one Python call.
        calls = b.rank == 3 ? b.shape[0] : 1;
        k = a.shape[a.rank-1];
        n = vector ? 1 : b.shape[b.rank-1];
        // The validated input extent bounds both row counts, including a
        // rank-three left operand flattened for a shared right operand.
        const auto rows = std::size_t(a.shape[0]) * (stacked ? std::size_t(a.shape[1]) : 1);
        m = b.rank == 3 ? std::size_t(a.shape[1]) : rows;
        auto dims = a.shape;
        const int ndim = a.rank - int(vector);
        if (!vector) dims[ndim-1] = static_cast<Index>(n);
        auto item = std::size_t(PyArray_ITEMSIZE(a.array));
        Py_ssize_t output_bytes;
        if (__builtin_mul_overflow(rows * item, n, &output_bytes)) {
            PyErr_SetString(PyExc_OverflowError, "output too large");
            return nullptr;
        }
        if (dest == Py_None) {
            dest = PyArray_SimpleNew(ndim, dims.data(), type);
            if (!dest) return nullptr;
        } else Py_INCREF(dest);
        if (!out.capture(dest, type, true)) {
            Py_DECREF(dest);
            return nullptr;
        }
        if (out.rank != ndim || !std::equal(dims.begin(), dims.begin()+ndim, out.shape.begin()) ||
            out.overlaps(a, item) || out.overlaps(b, item)) {
            Py_DECREF(dest);
            PyErr_SetString(PyExc_ValueError, "output must have the product shape and not overlap inputs");
            return nullptr;
        }
        return dest;
    }

    bool current() const noexcept {
        return a.current(type) && b.current(type) && out.current(type) && PyArray_ISWRITEABLE(out.array);
    }

    template<class T>
    int run(const NumericPlan* plan) const noexcept {
        auto* x = static_cast<const T*>(a.data);
        auto* y = static_cast<const T*>(b.data);
        auto* z = static_cast<T*>(out.data);
        for (std::size_t i = 0; i < calls; ++i) {
            int code;
            if (plan) {
                code = plan->execute(x, m*k, y, k*n, z, m*n);
            } else if constexpr (std::is_same_v<T, float>) {
                code = axon_math_matmul_f32(m,n,k,x,m*k,k,y,k*n,n,z,m*n,AXON_MATH_KERNEL_AUTO);
            } else {
                code = axon_math_matmul_f64(m,n,k,x,m*k,k,y,k*n,n,z,m*n,AXON_MATH_KERNEL_AUTO);
            }
            if (code != AXON_OK) return code;
            x += m*k; y += k*n; z += m*n;
        }
        return AXON_OK;
    }

    int execute(const NumericPlan* plan = nullptr) const noexcept {
        return type == NPY_FLOAT32 ? run<float>(plan) : run<double>(plan);
    }
};

PyObject* failure(int status) {
    return PyErr_Format(status == AXON_NUMERIC_BUSY ? PyExc_BlockingIOError : PyExc_RuntimeError,
                        "AXON execution failed (status %d)", status);
}

PyObject* matmul(PyObject*, PyObject* const* args, Py_ssize_t nargs, PyObject* names) {
    const auto keys = names ? PyTuple_GET_SIZE(names) : 0;
    if (nargs < 2 || nargs + keys > 3 ||
        (keys && PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(names, 0), "out") != 0))
        return PyErr_Format(PyExc_TypeError, "expected matmul(a, b, /, out=None)");
    Product product;
    PyObject* out = product.bind(args[0], args[1], nargs + keys == 3 ? args[2] : Py_None);
    if (!out) return nullptr;
    int status;
    Py_BEGIN_ALLOW_THREADS
    status = product.execute();
    Py_END_ALLOW_THREADS
    if (status == AXON_OK) return out;
    Py_DECREF(out);
    return failure(status);
}

#include "python_policy.inc"
#include "python_device.inc"
#include "python_panels.inc"

// Prepared plans retain their arrays. A graph retains plans and writes the
// caller's actual intermediate arrays in order, including independent outputs.
struct Step {
    PlanTiming timing;
    Product product;
    std::optional<NumericPlan> plan;
    std::optional<DeviceStep> device;
    std::unique_ptr<PackedProduct> packed;
    bool cache_hit{};
    bool running{};  // accessed with the GIL only

    int run_cpu(const Product& op) noexcept {
        if (packed) {
            packed->kernel.run(packed->op, &packed->layout, op.a.data, op.b.data, op.out.data);
            return AXON_OK;
        }
        return op.execute(plan ? &*plan : nullptr);
    }

    int run() noexcept {
        if (!device) return run_cpu(product);
        try {
            return device->plan.try_execute(device->a, device->b, device->out);
        } catch (const NumericError& e) { return e.status; }
          catch (...) { return AXON_NUMERIC_UNAVAILABLE; }
    }
    PyObject* output() const { return reinterpret_cast<PyObject*>(product.out.array); }
};
struct Steps : std::vector<AxonPythonStep> { PlanTiming timing; };

struct ExpressionState;
struct NoCall {};
template<class State>
struct Handle {
    PyObject_HEAD
    PyObject* owners;
    State* state;
    [[no_unique_address]] std::conditional_t<std::is_same_v<State, ExpressionState>, vectorcallfunc, NoCall> call;

    static int visit(PyObject* obj, visitproc visit, void* arg) {
        Py_VISIT(Py_TYPE(obj));
        Py_VISIT(reinterpret_cast<Handle*>(obj)->owners);
        return 0;
    }
    static int clear(PyObject* obj) {
        auto* h = reinterpret_cast<Handle*>(obj);
        delete std::exchange(h->state, nullptr);
        Py_CLEAR(h->owners);
        return 0;
    }
    static void destroy(PyObject* obj) {
        PyObject_GC_UnTrack(obj);
        clear(obj);
        auto* type = Py_TYPE(obj);
        type->tp_free(obj);
        Py_DECREF(type);
    }
    static PyObject* make(PyObject* cls, PyObject* refs, std::unique_ptr<State> value) {
        auto* type = reinterpret_cast<PyTypeObject*>(cls);
        auto* obj = type->tp_alloc(type, 0);
        if (obj) {
            auto* h = reinterpret_cast<Handle*>(obj);
            h->owners = Py_NewRef(refs);
            h->state = value.release();
        }
        return obj;
    }
};
using Plan = Handle<Step>;
using Graph = Handle<Steps>;

template<class H>
PyObject* timing(PyObject* obj, void*) {
    return reinterpret_cast<H*>(obj)->state->timing.report();
}

PyObject* set_deadline(PyObject* module, PyObject* args) {
    PyObject* obj;
    Py_ssize_t us;
    if (!PyArg_ParseTuple(args, "On:_deadline", &obj, &us)) return nullptr;
    if (us < 1 || std::uint64_t(us) > INT64_MAX / 1000)
        return PyErr_Format(PyExc_ValueError, "invalid deadline_us");
    const auto* types = static_cast<Module*>(PyModule_GetState(module));
    const auto* type = reinterpret_cast<PyObject*>(Py_TYPE(obj));
    PlanTiming* target{};
    if (type == types->plan) {
        auto& step = *reinterpret_cast<Plan*>(obj)->state;
        if (step.running) return PyErr_Format(PyExc_BlockingIOError, "plan already executing");
        target = &step.timing;
    } else if (type == types->graph) {
        auto& steps = *reinterpret_cast<Graph*>(obj)->state;
        if (*steps.front().running) return PyErr_Format(PyExc_BlockingIOError, "graph already executing");
        target = &steps.timing;
        // Runtime.prepare_chain may confirm the inherited deadline.
        if (target->deadline_ns == std::uint64_t(us) * 1000) Py_RETURN_NONE;
    } else return PyErr_Format(PyExc_TypeError, "expected a bound plan or graph");
    if (target->deadline_ns) return PyErr_Format(PyExc_ValueError, "deadline already bound");
    target->deadline_ns = std::uint64_t(us) * 1000;
    Py_RETURN_NONE;
}

PyObject* kernel(PyObject* obj, void*) {
    const auto& step = *reinterpret_cast<Plan*>(obj)->state;
    if (step.packed) return PyUnicode_FromString(step.packed->kernel.name);
    if (step.device) return PyUnicode_FromString(step.device->plan.kernel_name());
    if (step.plan) return PyUnicode_FromString(step.plan->kernel_name());
    const auto& p = step.product;
    auto path = p.type == NPY_FLOAT32 ? axon_math_matmul_packed_path_f32 : axon_math_matmul_packed_path_f64;
    return PyUnicode_FromString(path(p.m, p.n, p.k, AXON_MATH_KERNEL_AUTO));
}

PyObject* method(PyObject* obj, void*) {
    const auto& step = *reinterpret_cast<Plan*>(obj)->state;
    return PyUnicode_FromString(step.plan || step.device || step.packed ? "prepared" : "direct");
}

PyObject* device_name(PyObject* obj, void*) {
    const auto& step = *reinterpret_cast<Plan*>(obj)->state;
    return PyUnicode_FromString(step.device && step.device->plan.device() >= 0 ? "cuda" : "cpu");
}

PyObject* diagnostics(PyObject* obj, PyObject*) {
    const auto& step = *reinterpret_cast<Plan*>(obj)->state;
    if (step.running) return PyErr_Format(PyExc_BlockingIOError, "plan already executing");
    try {
        if (step.packed) return step.packed->diagnostics();
        if (step.device) return PyUnicode_FromString(step.device->plan.diagnostics().c_str());
        if (step.plan) return PyUnicode_FromString(step.plan->diagnostics().c_str());
        return PyUnicode_FromString(R"({"device":-1,"provider":"axon","method":"direct"})");
    } catch (const std::exception& e) { return PyErr_Format(PyExc_RuntimeError, "%s", e.what()); }
}

PyObject* provider_name(PyObject* obj, void*) {
    const auto& step = *reinterpret_cast<Plan*>(obj)->state;
    if (step.device) return PyUnicode_FromString(step.device->plan.provider_name());
    return PyUnicode_FromString(step.plan ? providers[step.plan->provider()].data() : "axon");
}

PyObject* plan_output(PyObject* obj, void*) {
    return Py_NewRef(reinterpret_cast<Plan*>(obj)->state->output());
}

bool ready(const Step& step) {
    if (step.running)
        PyErr_SetString(PyExc_BlockingIOError, "plan already executing");
    else if (!step.product.current() || (step.packed && !step.packed->current(step.product.type)))
        PyErr_SetString(PyExc_ValueError, "buffer address, shape, dtype, layout or writeability changed");
    else return true;
    return false;
}

#include "python_expression.inc"

PyObject* execute_plan(PyObject* obj, PyObject*) {
    auto& step = *reinterpret_cast<Plan*>(obj)->state;
    const auto since = step.timing.start();
    if (!ready(step)) return nullptr;
    step.running = true;
    int status;
    Py_BEGIN_ALLOW_THREADS
    status = step.run();
    Py_END_ALLOW_THREADS
    step.running = false;
    if (status) return failure(status);
    if (step.timing.late(since)) return step.timing.timeout();
    return Py_NewRef(step.output());
}

#include "python_observer.inc"

PyObject* plan_counters(PyObject* obj, PyObject* arg) {
    if (!PyLong_Check(arg) || PyBool_Check(arg))
        return PyErr_Format(PyExc_TypeError, "iterations must be an integer");
    const Py_ssize_t iterations = PyLong_AsSsize_t(arg);
    if (PyErr_Occurred()) return nullptr;
    if (iterations <= 0) return PyErr_Format(PyExc_ValueError, "iterations must be positive");

    auto& step = *reinterpret_cast<Plan*>(obj)->state;
    if (!ready(step)) return nullptr;
    step.running = true;
    int status = AXON_OK;
    counters::Report report{};
    Py_BEGIN_ALLOW_THREADS
    try {
        report = counters::measure([&] {
            for (Py_ssize_t i = 0; i < iterations; ++i)
                if ((status = step.run()) != AXON_OK) break;
        });
    } catch (...) {
        // Restore the GIL and the plan's availability before raising.
        status = AXON_INTERNAL;
    }
    Py_END_ALLOW_THREADS
    step.running = false;
    if (status) return failure(status);

    PyObject* events = PyDict_New();
    if (!events) return nullptr;
    for (const auto& event : report.events) {
        const auto scaled = event.scaled();
        PyObject* entry = Py_BuildValue("{s:s,s:i,s:K,s:K,s:N,s:N}",
            "status", event.status().data(), "errno", event.error,
            "enabled_ns", static_cast<unsigned long long>(event.enabled_ns),
            "running_ns", static_cast<unsigned long long>(event.running_ns),
            "raw", event.raw ? PyLong_FromUnsignedLongLong(*event.raw) : Py_NewRef(Py_None),
            "scaled", scaled ? PyFloat_FromDouble(static_cast<double>(*scaled)) : Py_NewRef(Py_None));
        if (!entry || PyDict_SetItemString(events, event.event.data(), entry) < 0) {
            Py_XDECREF(entry);
            Py_DECREF(events);
            return nullptr;
        }
        Py_DECREF(entry);
    }
    return Py_BuildValue("{s:n,s:K,s:N}", "iterations", iterations,
                         "elapsed_ns", static_cast<unsigned long long>(report.elapsed_ns), "events", events);
}

PyObject* execute_graph(PyObject* obj, PyObject*) {
    auto& steps = *reinterpret_cast<Graph*>(obj)->state;
    const auto since = steps.timing.start();
    // Check the entire sequence before writing its first output.
    for (const auto& step : steps) if (!step.ready(step.state)) return nullptr;
    for (const auto& step : steps) *step.running = true;
    int status = AXON_OK;
    Py_BEGIN_ALLOW_THREADS
    for (const auto& step : steps)
        if ((status = step.run(step.state)) != AXON_OK) break;
    Py_END_ALLOW_THREADS
    for (const auto& step : steps) *step.running = false;
    if (status) return failure(status);
    if (steps.timing.late(since)) return steps.timing.timeout();
    return Py_NewRef(steps.back().output);
}

PyObject* make_graph(PyObject* module, PyObject* sequence) {
    auto* types = static_cast<Module*>(PyModule_GetState(module));
    PyObject* refs = PySequence_Tuple(sequence);
    if (!refs) return nullptr;
    PyObject* result = nullptr;
    try {
        auto steps = std::make_unique<Steps>();
        const Py_ssize_t count = PyTuple_GET_SIZE(refs);
        if (!count) PyErr_SetString(PyExc_ValueError, "expected at least one plan");
        steps->reserve(count);
        for (Py_ssize_t i = 0; i < count; ++i) {
            auto* obj = PyTuple_GET_ITEM(refs, i);
            const auto* type = reinterpret_cast<PyObject*>(Py_TYPE(obj));
            if (type == types->fft) {
                steps->push_back(axon_python_fft_step(obj));
            } else if (type == types->plan) {
                auto* state = reinterpret_cast<Plan*>(obj)->state;
                // A graph is one request. Use the tightest nonzero bound
                // across its members and measure once for the whole graph.
                const auto ns = state->timing.deadline_ns;
                auto& deadline = steps->timing.deadline_ns;
                if (ns && (!deadline || ns < deadline)) deadline = ns;
                steps->push_back({state, &state->running, state->output(),
                    [](const void* p) { return ready(*static_cast<const Step*>(p)); },
                    [](void* p) noexcept { return static_cast<Step*>(p)->run(); }});
            } else {
                PyErr_SetString(PyExc_TypeError, "graph requires MatmulPlan or FFTPlan instances");
                break;
            }
        }
        if (!PyErr_Occurred()) result = Graph::make(types->graph, refs, std::move(steps));
    } catch (const std::exception&) { PyErr_NoMemory(); }
    Py_DECREF(refs);
    return result;
}

Runtime& get_runtime(Module& module, bool preparing = true) {
    // hardware_key already needs the CPU snapshot during module import.
    // Keep it in the default numeric runtime instead of detecting twice.
    // The first-use profile still describes the first actual preparation.
    if (!module.runtime) {
        RuntimeOptions options;
        options.numeric_only = true;
        options.backend = Parallel::serial;
        auto runtime = std::make_unique<Runtime>(std::move(options));
        runtime->initialize();
        module.runtime = runtime.release();
    }
    if (preparing) module.prepared = true;
    return *module.runtime;
}

PyObject* runtime_ready(PyObject* module, PyObject*) {
    return PyBool_FromLong(static_cast<Module*>(PyModule_GetState(module))->prepared);
}

#include "python_runtime.inc"

// Reuse the runtime's hardware snapshot. Inspecting a candidate alone does
// not turn the next actual preparation into a warm preparation.
const hardware::Profile* panel_hardware(PyObject* module, PyObject* context) {
    auto* cpu = context == Py_None ? nullptr : get_cpu_context(context);
    if (PyErr_Occurred()) return nullptr;
    const auto& rt = cpu && cpu->configured ? *cpu->configured :
        get_runtime(*static_cast<Module*>(PyModule_GetState(module)), false);
    return &rt.plan().hardware;
}

hardware::CacheGeometry panel_geometry(PyObject* context, const hardware::Profile& hw) {
    // Cache geometry describes the first allowed CPU at detection time.
    // Suppress the diagnostic if the preparing thread has moved elsewhere.
    cpu_set_t mask{};
    if (hw.cpus.empty() || hw.cpus.front() < 0 || hw.cpus.front() >= CPU_SETSIZE ||
        sched_getaffinity(0, sizeof(mask), &mask)) return {};
    for (int i = 0; i <= hw.cpus.front(); ++i)
        if (bool(CPU_ISSET(i, &mask)) != (i == hw.cpus.front())) return {};
    if (context == Py_None) return hardware::cache_geometry(hw);
    auto& cached = get_cpu_context(context)->panel_geometry; // validated by panel_hardware
    if (!cached) cached = hardware::cache_geometry(hw);
    return *cached;
}

NumericPlan prepare_product(Module& module, const Product& p, unsigned provider, std::uint64_t expected,
                            CpuRuntime* context, bool& hit, bool reuse_only) {
    auto op = numeric_options(AXON_NUMERIC_MATMUL, p.type == NPY_FLOAT32 ? 32 : 64, p.n);
    op.m = p.m;
    op.k = p.k;
    op.provider = provider;
    auto offset = [](const View& v) { return unsigned(reinterpret_cast<uintptr_t>(v.data) % 64); };
    const NumericAlignment offsets{offset(p.a), offset(p.b), offset(p.out)};
    if (context) return context->get(module, p, op, offsets, expected, hit, reuse_only);
    return get_runtime(module).prepare_numeric(op, offsets, expected);
}

PyObject* prepare_matmul(PyObject* module, PyObject* args, PyObject* kwargs) {
    PyObject *a, *b, *output = Py_None;
    const char* provider = nullptr;
    const char* mode = "prepared";
    const char* device = "cpu";
    PyObject *context = Py_None, *packing = Py_None, *reuse_only = Py_False;
    Py_ssize_t expected = 0;
    static const char* names[] = {"a", "b", "out", "provider", "method", "device", "expected_calls",
                                  "_context", "_packing", "_reuse_only", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|O$sssnOOO:prepare_matmul", const_cast<char**>(names),
                                     &a, &b, &output, &provider, &mode, &device, &expected, &context, &packing,
                                     &reuse_only)) return nullptr;
    const std::string_view target(device);
    if (!PyBool_Check(reuse_only)) return PyErr_Format(PyExc_TypeError, "expected a bool for _reuse_only");
    if ((target != "cpu" && target != "cuda" && target != "auto") ||
        (expected < 1 && kwargs && PyDict_GetItemString(kwargs, "expected_calls")))
        return PyErr_Format(PyExc_ValueError, "invalid device or expected_calls");
    if (!provider) provider = target == "cpu" ? "axon" : "auto";
    if (reuse_only == Py_True && (target == "cuda" || std::string_view(provider) != "auto" || context == Py_None))
        return PyErr_Format(PyExc_ValueError, "reuse needs an existing automatic selection context");
    if (target != "cpu" && std::string_view(provider) != "auto")
        return PyErr_Format(PyExc_ValueError, "device comparison or CUDA conflicts with a CPU provider");
    const bool direct = std::string_view(mode) == "direct";
    if (direct ? std::string_view(provider) != "axon" : std::string_view(mode) != "prepared")
        return PyErr_Format(PyExc_ValueError, "expected 'prepared' or 'direct' with provider='axon'");
    const auto it = std::find(providers.begin(), providers.end(), provider);
    if (it == providers.end())
        return PyErr_Format(PyExc_ValueError, "unknown provider '%s'", provider);
    auto* cpu = target == "cpu" && context != Py_None ? get_cpu_context(context) : nullptr;
    if (PyErr_Occurred()) return nullptr;
    Product product;
    auto* out = product.bind(a, b, output);
    if (!out) return nullptr;
    auto* refs = packing == Py_None ? PyTuple_Pack(3, a, b, out) : PyTuple_Pack(4, a, b, out, packing);
    Py_DECREF(out);
    if (!refs) return nullptr;
    auto* types = static_cast<Module*>(PyModule_GetState(module));
    PyObject* result = nullptr;
    try {
        auto step = std::make_unique<Step>();
        step->product = product;
        if (packing != Py_None) {
            if (target != "cpu" || direct || it - providers.begin() != AXON_NUMERIC_AXON)
                throw std::invalid_argument("packing requires a prepared AXON CPU plan");
            step->packed = std::make_unique<PackedProduct>();
            const auto& rt = cpu && cpu->configured ? *cpu->configured : get_runtime(*types);
            if (!step->packed->bind(step->product, packing, rt.plan().hardware)) {
                Py_DECREF(refs);
                return nullptr;
            }
            if (step->packed->snapshot) {
                if (PyTuple_SetItem(refs, 1, Py_NewRef(Py_None)) < 0) {
                    Py_DECREF(refs);
                    return nullptr;
                }
            }
        } else if (target != "cpu") {
            if (product.b.rank == 3) throw std::invalid_argument("device plans require a shared right operand");
            step->device.emplace(DeviceStep::prepare(product, target == "auto", expected, context,
                                                     reuse_only == Py_True));
            step->cache_hit = step->device->plan.calibration_reused();
        } else if (!direct) {
            step->plan.emplace(prepare_product(*types, product, unsigned(it-providers.begin()), expected, cpu,
                                               step->cache_hit, reuse_only == Py_True));
        }
        result = Plan::make(types->plan, refs, std::move(step));
    } catch (const std::bad_alloc&) { PyErr_NoMemory(); }
      catch (const std::exception& ex) { PyErr_SetString(PyExc_RuntimeError, ex.what()); }
    Py_DECREF(refs);
    return result;
}

PyObject* cache_hit(PyObject* obj, void*) {
    return PyBool_FromLong(reinterpret_cast<Plan*>(obj)->state->cache_hit);
}

PyGetSetDef properties[] = {
    {"timing", timing<Plan>, nullptr, "Deadline and last completed execution time.", nullptr},
    {"cache_hit", cache_hit, nullptr, "Reused a native plan without retaining previous buffers.", nullptr},
    {"device", device_name, nullptr, "Selected execution device.", nullptr},
    {"method", method, nullptr, "Bound direct call or reusable numeric plan.", nullptr},
    {"kernel", kernel, nullptr, "Selected CPU kernel.", nullptr},
    {"provider", provider_name, nullptr, "Selected numeric provider.", nullptr},
    {"out", plan_output, nullptr, "The bound output array.", nullptr},
    {}
};
PyMethodDef plan_methods[] = {
    {"counters", plan_counters, METH_O, "Run N times and report user-space CPU events on the calling thread."},
    {"diagnostics", diagnostics, METH_NOARGS, "Plan diagnostics as JSON."},
    {"execute", execute_plan, METH_NOARGS, "Use the current contents of the bound arrays and return out."},
    {}
};
PyObject* graph_output(PyObject* obj, void*) {
    return Py_NewRef(reinterpret_cast<Graph*>(obj)->state->back().output);
}

PyGetSetDef graph_properties[] = {
    {"timing", timing<Graph>, nullptr, "Deadline and last completed execution time.", nullptr},
    {"out", graph_output, nullptr, "The last output of the graph.", nullptr},
    {}
};
PyMethodDef graph_methods[] = {
    {"execute", execute_graph, METH_NOARGS, "Execute in declaration order and return the final output."},
    {}
};

template<class HandleType>
PyObject* new_type(const char* name, PyMethodDef* methods, PyGetSetDef* getters = nullptr) {
    constexpr bool callable = std::is_same_v<HandleType, Expression>;
    static PyMemberDef expression_members[] = {
        {"__vectorcalloffset__", T_PYSSIZET, offsetof(Expression, call), READONLY, nullptr},
        {}
    };
    PyType_Slot slots[] = {
        {Py_tp_dealloc, reinterpret_cast<void*>(HandleType::destroy)},
        {Py_tp_traverse, reinterpret_cast<void*>(HandleType::visit)},
        {Py_tp_clear, reinterpret_cast<void*>(HandleType::clear)},
        {Py_tp_methods, methods},
        {getters ? Py_tp_getset : 0, getters},
        {callable ? Py_tp_call : 0, reinterpret_cast<void*>(PyVectorcall_Call)},
        {callable ? Py_tp_members : 0, expression_members},
        {}
    };
    PyType_Spec spec{name, sizeof(HandleType), 0, Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC |
        Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_DISALLOW_INSTANTIATION |
        (callable ? Py_TPFLAGS_HAVE_VECTORCALL : 0), slots};
    return PyType_FromSpec(&spec);
}

#include "python_hardware.inc"

PyMethodDef methods[] = {
    {"_observe_plan", observe_plan, METH_VARARGS, "Observe an existing CPU matmul plan."},
    {"_bind_expression", bind_expression, METH_VARARGS, "Bind mutable CPU graph inputs."},
    {"_cpu_arena", make_cpu_arena, METH_O, "Bind a serial CPU context and its managed budget together."},
    {"_hardware_profile", hardware_profile, METH_NOARGS, "Hardware and resource hints."},
    {"_memory_budget", new_budget, METH_O, "Shared memory budget for a runtime."},
    {"_budget_stats", budget_info, METH_O, "Read managed budget statistics."},
    {"_deadline", set_deadline, METH_VARARGS, "Set a preparation-time deadline."},
    {"matmul", reinterpret_cast<PyCFunction>(reinterpret_cast<void(*)()>(matmul)), METH_FASTCALL | METH_KEYWORDS,
     "matmul(a, b, /, out=None)\nMultiply packed matrices or stacks without copying inputs."},
    {"prepare_matmul", reinterpret_cast<PyCFunction>(reinterpret_cast<void(*)()>(prepare_matmul)), METH_VARARGS | METH_KEYWORDS,
     "prepare_matmul(a, b, out=None, *, provider='axon', method='prepared', device='cpu', expected_calls=...)\nBind arrays and select a reusable plan."},
    {"_packing_width", packing_width, METH_VARARGS, "CPU stripe width in elements."},
    {"_panel_info", panel_info, METH_VARARGS, "Inspect a supported CPU snapshot layout without allocating it."},
    {"_pack_constant", pack_constant, METH_VARARGS, "Create a shared, read-only CPU matrix panel."},
    {"_cpu_context", make_cpu_context, METH_VARARGS, "Create private CPU preparation state."},
    {"_runtime_ready", runtime_ready, METH_NOARGS, "Whether the default CPU runtime has prepared a plan."},
    {"graph", make_graph, METH_O, "graph(plans)\nRun a sequence of bound plans in one native invocation."},
    {}
};

int traverse(PyObject* module, visitproc visit, void* arg) {
    auto* s = static_cast<Module*>(PyModule_GetState(module));
    if (!s) return 0;
    Py_VISIT(s->plan);
    Py_VISIT(s->fft);
    Py_VISIT(s->graph);
    Py_VISIT(s->expression);
    Py_VISIT(s->observer);
    return 0;
}
int clear(PyObject* module) {
    auto* s = static_cast<Module*>(PyModule_GetState(module));
    if (!s) return 0;
    Py_CLEAR(s->plan);
    Py_CLEAR(s->fft);
    Py_CLEAR(s->graph);
    Py_CLEAR(s->expression);
    Py_CLEAR(s->observer);
    delete std::exchange(s->runtime, nullptr);
    return 0;
}
void free_module(void* module) {
    clear(static_cast<PyObject*>(module));
}
PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "axon", "AXON native NumPy operations.",
    sizeof(Module), methods, nullptr, traverse, clear, free_module
};
} // namespace

axon::Runtime& axon_python_runtime(PyObject* module) {
    return get_runtime(*static_cast<Module*>(PyModule_GetState(module)));
}

static int register_policy(PyObject* module) {
    auto* policy = PyImport_ImportModule("_axon_runtime");
    if (!policy) return -1;
    auto* runtime = PyObject_GetAttrString(policy, "Runtime");
    Py_DECREF(policy);
    if (!runtime) return -1;
    const int result = PyModule_AddObjectRef(module, "Runtime", runtime);
    Py_DECREF(runtime);
    if (result < 0) return -1;
    try {
        auto& state = *static_cast<Module*>(PyModule_GetState(module));
        const auto& hardware = get_runtime(state, false).plan().hardware;
        const auto key = axon::device::hardware_key(hardware);
#ifdef AXON_PY_CPU_BLAS
        if (PyModule_AddIntConstant(module, "_cpu_blas", 1) < 0) return -1;
#endif
        if (PyModule_AddIntConstant(module, "_dense_blas", hardware.avx2 && hardware.fma) < 0) return -1;
        if (PyModule_AddStringConstant(module, "hardware_key", key.c_str()) < 0) return -1;
        return PyModule_AddStringConstant(module, "runtime_build_id", axon::device::runtime_build_id().data());
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_ImportError, e.what());
        return -1;
    }
}

PyMODINIT_FUNC PyInit_axon() {
    import_array();
    if (std::string_view(axon_math_build_id()) != AXON_MATH_BUILD_ID)
        return PyErr_Format(PyExc_ImportError, "libaxon_math.so does not match this AXON Python build");
    auto* module = PyModule_Create(&definition);
    if (!module) return nullptr;
    auto* state = static_cast<Module*>(PyModule_GetState(module));
    state->plan = new_type<Plan>("axon.MatmulPlan", plan_methods, properties);
    if (state->plan) state->graph = new_type<Graph>("axon.Graph", graph_methods, graph_properties);
    static PyMethodDef no_methods[] = {{}};
    if (state->graph) state->expression = new_type<Expression>("axon.CpuExpression", no_methods,
                                                              expression_properties);
    if (state->expression) state->observer = new_type<Observer>("axon.PlanObserver", observer_methods);
    if (!state->observer || PyModule_AddObjectRef(module, "MatmulPlan", state->plan) < 0 ||
        PyModule_AddObjectRef(module, "Graph", state->graph) < 0 ||
        PyModule_AddStringConstant(module, "math_build_id", axon_math_build_id()) < 0 ||
        axon_python_register_pool(module) < 0 || axon_python_register_fft(module, &state->fft) < 0 ||
#ifdef AXON_HAS_INFERENCE
        axon_python_register_inference(module) < 0 ||
#endif
        register_device(module) < 0 || register_policy(module) < 0) {
        Py_DECREF(module);
        return nullptr;
    }
    return module;
}
