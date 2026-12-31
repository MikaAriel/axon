// Synchronous AXIR binding. The NumPy objects own storage, never raw buffer
// snapshots. Recheck layout and overlap at each call after a possible resize.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define PY_ARRAY_UNIQUE_SYMBOL AXON_PY_ARRAY_API
#define NO_IMPORT_ARRAY
#include <numpy/arrayobject.h>
#include <axon/inference_session.hpp>
#include <axon/task/slot_worker.hpp>
#include <unistd.h>
#include <variant>

namespace {
using namespace axon::inference;
using Array=PyArrayObject;
std::uint64_t owner_token() {
    auto& id=axon::task::detail::slot_producer;
    if (!id) id=axon::task::detail::next_slot_id();
    return id;
}
struct State {
    std::variant<Session,Engine> plan;
    Shape input() const { return std::visit([](const auto& p){return p.input();},plan); }
    Shape output() const { return std::visit([](const auto& p){return p.output();},plan); }
    void run(std::span<const float> x,std::span<float> y) {
        std::visit([&](auto& p){p.run(x,y);},plan);
    }
    std::string explain() const {
        if (auto s=std::get_if<Session>(&plan)) return s->explain();
        return std::get<Engine>(plan).diagnostics();
    }
    const pid_t pid=getpid();
    const std::uint64_t owner=owner_token();
};
struct Model {
    PyObject_HEAD
    State* state;
    PyObject* input;
    PyObject* output;
};
struct Unlock {
    PyThreadState* saved=PyEval_SaveThread();
    ~Unlock() { PyEval_RestoreThread(saved); }
};
struct Release { void operator()(PyObject* p) const { Py_XDECREF(p); } };
using Object=std::unique_ptr<PyObject,Release>;

bool owner(Model* m) {
    if (!m->state || m->state->pid!=getpid() || m->state->owner!=axon::task::detail::slot_producer) {
        PyErr_SetString(PyExc_RuntimeError,"prepare a new session on this thread and process");
        return false;
    }
    return true;
}

bool layout(PyObject* obj,Shape shape,bool write) {
    if (!PyArray_CheckExact(obj)) {
        PyErr_SetString(PyExc_TypeError,"expected a plain NumPy ndarray");
        return false;
    }
    auto a=reinterpret_cast<Array*>(obj);
    if (PyArray_NDIM(a)!=2 || PyArray_TYPE(a)!=NPY_FLOAT32 || !PyArray_ISNOTSWAPPED(a) ||
        !PyArray_ISCARRAY_RO(a) || (write && !PyArray_ISWRITEABLE(a)) ||
        !PyArray_DATA(a) || PyArray_DIM(a,0)<=0 || PyArray_DIM(a,1)<=0 ||
        (shape.rows && (std::size_t(PyArray_DIM(a,0))!=shape.rows ||
                        std::size_t(PyArray_DIM(a,1))!=shape.cols))) {
        PyErr_SetString(PyExc_ValueError,"expected exact packed native FP32 shape and writable output");
        return false;
    }
    return true;
}

float* ptr(PyObject* obj) {
    return static_cast<float*>(PyArray_DATA(reinterpret_cast<Array*>(obj)));
}

bool buffers(Model* m,PyObject* x,PyObject* y) {
    const auto in=m->state->input(), out=m->state->output();
    if (!layout(x,in,false) || !layout(y,out,true)) return false;
    auto a=reinterpret_cast<std::uintptr_t>(ptr(x)), b=reinterpret_cast<std::uintptr_t>(ptr(y));
    if (a>UINTPTR_MAX-in.size()*4 || b>UINTPTR_MAX-out.size()*4 ||
        (a<b+out.size()*4 && b<a+in.size()*4)) {
        PyErr_SetString(PyExc_ValueError,"input and output ranges must be valid and disjoint");
        return false;
    }
    return true;
}

PyObject* bind(Model* m,PyObject* args,PyObject* kw) {
    static const char* names[]{"input","output",nullptr};
    PyObject *x,*y;
    if (!owner(m) || !PyArg_ParseTupleAndKeywords(args,kw,"OO:bind",const_cast<char**>(names),&x,&y) ||
        !buffers(m,x,y)) return nullptr;
    Py_INCREF(x);
    Py_INCREF(y);
    auto old_x=m->input, old_y=m->output;
    m->input=x;
    m->output=y;
    Py_DECREF(old_x);
    Py_DECREF(old_y);
    return Py_NewRef(m);
}
PyObject* run(Model* m,PyObject* const* args,Py_ssize_t n) try {
    if (!owner(m)) return nullptr;
    if (n>1) return PyErr_Format(PyExc_TypeError,"run takes zero or one input");
    auto x=n ? args[0] : m->input;
    if (!buffers(m,x,m->output)) return nullptr;
    auto& s=*m->state;
    auto a=ptr(x), b=ptr(m->output);
    {
        Unlock released;
        s.run({a,s.input().size()},{b,s.output().size()});
    }
    return Py_NewRef(m->output);
} catch (const std::exception& e) { return PyErr_Format(PyExc_RuntimeError,"%s",e.what()); }

PyObject* explain(Model* m,PyObject*) try {
    if (!owner(m)) return nullptr;
    auto report=m->state->explain();
    return PyUnicode_FromStringAndSize(report.data(),report.size());
} catch (const std::exception& e) { return PyErr_Format(PyExc_RuntimeError,"%s",e.what()); }
PyObject* input(Model* m,PyObject*) { return owner(m) ? Py_NewRef(m->input) : nullptr; }
PyObject* output(Model* m,PyObject*) { return owner(m) ? Py_NewRef(m->output) : nullptr; }
void dispose(Model* m) {
    // Do not join inherited worker threads or enter an inherited GPU context.
    if (m->state && m->state->pid==getpid()) delete m->state;
    Py_XDECREF(m->input);
    Py_XDECREF(m->output);
    auto type=Py_TYPE(m);
    type->tp_free(reinterpret_cast<PyObject*>(m));
    Py_DECREF(type);
}

PyObject* allocate(Shape s) {
    npy_intp dims[]{npy_intp(s.rows),npy_intp(s.cols)};
    return PyArray_ZEROS(2,dims,NPY_FLOAT32,0);
}
std::filesystem::path path(PyObject* obj) {
    PyObject* b{};
    if (!PyUnicode_FSConverter(obj,&b)) throw std::invalid_argument("invalid filesystem path");
    Object owned(b);
    return PyBytes_AS_STRING(b);
}

PyObject* wrap(PyObject* type,std::unique_ptr<State> state) {
    auto t=reinterpret_cast<PyTypeObject*>(type);
    auto m=reinterpret_cast<Model*>(t->tp_alloc(t,0));
    if (!m) return nullptr;
    Object result(reinterpret_cast<PyObject*>(m));
    m->state=state.release();
    m->input=allocate(m->state->input());
    if (!m->input) return nullptr;
    m->output=allocate(m->state->output());
    return m->output ? result.release() : nullptr;
}

// Explicit single-CPU engine for one-shot jobs. It never opens CUDA, runs
// the Session tuner, reads profiles, or claims a latency qualification.
PyObject* load_cpu(PyObject* type,PyObject* args,PyObject* kw) try {
    static const char* names[]{"model","fuse",nullptr};
    PyObject *model,*fuse=Py_False;
    if (!PyArg_ParseTupleAndKeywords(args,kw,"O|$O:load_cpu",const_cast<char**>(names),&model,&fuse))
        return nullptr;
    if (!PyBool_Check(fuse)) return PyErr_Format(PyExc_TypeError,"fuse requires bool");
    Options options;
    options.fuse_cpu=fuse==Py_True;
    const auto filename=path(model);
    auto state=[&] {
        Unlock released;
        return std::make_unique<State>(State{Engine::load(filename,options)});
    }();
    return wrap(type,std::move(state));
} catch (const std::invalid_argument& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError,e.what());
    return nullptr;
} catch (const std::exception& e) { return PyErr_Format(PyExc_RuntimeError,"%s",e.what()); }

PyObject* prepare(PyObject* type,PyObject* args,PyObject* kw) try {
    static const char* names[]{"model","example","cpu_threads","expected_calls","cuda_idle",
                               "profiles","optimize","latency_ns","mode",nullptr};
    PyObject *model,*example=Py_None,*profiles=Py_None;
    int threads=1;
    PyObject *cuda=Py_False,*optimize=Py_True;
    long long calls=128,latency=0;
    const char* mode="latency";
    if (!PyArg_ParseTupleAndKeywords(args,kw,"O|O$iLOOOLs:prepare",const_cast<char**>(names),
                                      &model,&example,&threads,&calls,&cuda,&profiles,&optimize,&latency,&mode))
        return nullptr;
    if (!PyBool_Check(cuda) || !PyBool_Check(optimize))
        return PyErr_Format(PyExc_TypeError,"cuda_idle and optimize require bool");
    if (threads<1 || threads>16 || calls<=0 || latency<0)
        throw std::invalid_argument("invalid cpu_threads, expected_calls or latency_ns");
    axon::PrepareOptions options;
    if (std::string_view(mode)=="throughput") options.mode=Mode::throughput;
    else if (std::string_view(mode)!="latency") throw std::invalid_argument("expected latency or throughput");
    options.cuda_idle=cuda==Py_True;
    options.expected_calls=calls;
    options.cpu_threads=threads;
    options.optimize=optimize==Py_True;
    options.latency=std::chrono::nanoseconds(latency);
    if (profiles!=Py_None) options.profiles=path(profiles);
    auto filename=path(model);
    Goal goal=options.goal();
    std::vector<float> example_view;
    if (example!=Py_None) {
        if (!layout(example,{},false)) return nullptr;
        auto a=reinterpret_cast<Array*>(example);
        goal.input={std::size_t(PyArray_DIM(a,0)),std::size_t(PyArray_DIM(a,1))};
        if (goal.input.size()>(1u<<28)) throw std::invalid_argument("example too large");
        example_view.assign(ptr(example),ptr(example)+goal.input.size());
    }
    auto state=[&] {
        Unlock released;
        return std::make_unique<State>(State{example_view.empty() ? Session::prepare(filename,goal)
                                : Session::prepare(filename,example_view,goal)});
    }();
    return wrap(type,std::move(state));
} catch (const std::invalid_argument& e) {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError,e.what());
    return nullptr;
} catch (const std::exception& e) { return PyErr_Format(PyExc_RuntimeError,"%s",e.what()); }

template<class F> PyCFunction method(F f) { return reinterpret_cast<PyCFunction>(reinterpret_cast<void(*)()>(f)); }
PyMethodDef methods[]{
    {"run",method(run),METH_FASTCALL,"run([x]) -> reusable output. Do not mutate buffers during execution."},
    {"bind",method(bind),METH_VARARGS|METH_KEYWORDS,"bind(input, output) -> self. Retain disjoint packed FP32 arrays."},
    {"input_buffer",method(input),METH_NOARGS,"Return the bound input array."},
    {"output_buffer",method(output),METH_NOARGS,"Return the reusable output. Copy to retain a result."},
    {"explain",method(explain),METH_NOARGS,"Return native session or fixed engine diagnostics as JSON."},
    {}
};
} // namespace

int axon_python_register_inference(PyObject* module) {
    static PyType_Slot slots[]{{Py_tp_methods,methods},{Py_tp_dealloc,reinterpret_cast<void*>(dispose)},{}};
    static PyType_Spec spec{"axon.InferenceSession",sizeof(Model),0,
        Py_TPFLAGS_DEFAULT|Py_TPFLAGS_IMMUTABLETYPE|Py_TPFLAGS_DISALLOW_INSTANTIATION,slots};
    static PyMethodDef factory{"prepare",method(prepare),METH_VARARGS|METH_KEYWORDS,
        "prepare(model, example=None, *, cpu_threads=1, expected_calls=128, cuda_idle=False, "
        "profiles=None, optimize=True, latency_ns=0, mode='latency') -> synchronous AXIR session."};
    static PyMethodDef loader{"load_cpu",method(load_cpu),METH_VARARGS|METH_KEYWORDS,
        "load_cpu(model, *, fuse=False) -> fixed CPU engine with reusable buffers, no profile survey."};
    Object type(PyType_FromSpec(&spec));
    if (!type) return -1;
    Object fn(PyCFunction_New(&factory,type.get()));
    if (!fn || PyModule_AddObjectRef(module,"InferenceSession",type.get())<0) return -1;
    if (PyModule_AddObjectRef(module,"prepare",fn.get())<0) return -1;
    Object load(PyCFunction_New(&loader,type.get()));
    return load ? PyModule_AddObjectRef(module,"load_cpu",load.get()) : -1;
}
