// A private wrapper retaining the original plan. Unobserved execute() has
// no trace branch. No Python callback, heap operation or file on the producer.
struct PythonObservation {
    using Event = workload::Event;
    std::vector<Event> events;
    std::size_t count{};
    std::uint64_t call{}, op{};
    unsigned interval{}, skip{};
    bool busy{}, closed{};
    workload::Recorder recorder;
    static void collect(const Event& event,void* user) noexcept {
        auto& self=*static_cast<PythonObservation*>(user);
        auto& copy=self.events[self.count++]; // synchronous single drain, same capacity
        copy=event;
        copy.sequence=event.correlation; // sequence includes calls bypassing the ring
    }
    PythonObservation(unsigned capacity,unsigned every,std::uint64_t id)
        :events(capacity),op(id),interval(every),recorder({.capacity=capacity,.async=false},collect,this) {}
};
using Observer=Handle<PythonObservation>;

PyObject* observe_plan(PyObject* module,PyObject* args) {
    PyObject* plan;
    Py_ssize_t capacity,every,op;
    if (!PyArg_ParseTuple(args,"Onnn:_observe_plan",&plan,&capacity,&every,&op)) return nullptr;
    auto* types=static_cast<Module*>(PyModule_GetState(module));
    if (reinterpret_cast<PyObject*>(Py_TYPE(plan))!=types->plan)
        return PyErr_Format(PyExc_TypeError,"expected MatmulPlan");
    if (capacity<2 || capacity>4096 || (capacity&(capacity-1)) || every<1 || every>INT32_MAX || op<1)
        return PyErr_Format(PyExc_ValueError,"invalid trace options");
    auto& step=*reinterpret_cast<Plan*>(plan)->state;
    const auto& p=step.product;
    if (!ready(step)) return nullptr;
    if (step.device || step.packed || p.a.rank!=2 || p.b.rank!=2 || PyArray_ISWRITEABLE(p.a.array) ||
        p.a.overlaps(p.b,PyArray_ITEMSIZE(p.a.array)))
        return PyErr_Format(PyExc_ValueError,"expected plain CPU W @ X with disjoint read-only W");
    try {
        return Observer::make(types->observer,plan,std::make_unique<PythonObservation>(capacity,every,op));
    } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
      catch (const std::exception& e) { return PyErr_Format(PyExc_RuntimeError,"%s",e.what()); }
}

PyObject* observed_execute(PyObject* obj,PyObject*) {
    auto* h=reinterpret_cast<Observer*>(obj);
    auto& watch=*h->state;
    auto& step=*reinterpret_cast<Plan*>(h->owners)->state;
    if (watch.closed) return PyErr_Format(PyExc_RuntimeError,"observation finished");
    if (watch.busy || step.running) return PyErr_Format(PyExc_BlockingIOError,"plan already executing");
    const auto& p=step.product;
    // This observer belongs to one plan. Skip TLS scope setup and ring
    // ownership changes on unsampled calls. Keep normal plan validation.
    const auto v=++watch.call;
    if (watch.skip) {
        --watch.skip;
        if (PyArray_ISWRITEABLE(p.a.array))
            return PyErr_Format(PyExc_ValueError,"weight must stay read-only");
        watch.busy=true;
        auto* result=execute_plan(h->owners,nullptr);
        watch.busy=false;
        return result;
    }
    watch.skip=watch.interval-1;
    try {
        workload::Scope scope(watch.recorder);
        scope.context({watch.op,{1,v,1},{2,v,1},0,step.timing.deadline_ns,v});
        workload::detail::Ticket t(workload::Kind::Product);
        if (t.event) {
            auto& e=*t.event;
            e.bound=true;
            e.cpu_weights={3,1,1};
            e.bits=p.type==NPY_FLOAT32?32:64;
            e.rows=e.cpu_rows=p.m; e.inner=p.k; e.columns=e.stride=p.n;
        }
        if (PyArray_ISWRITEABLE(p.a.array))
            return PyErr_Format(PyExc_ValueError,"weight must stay read-only");
        watch.busy=true;
        PyObject* result=execute_plan(h->owners,nullptr);
        watch.busy=false;
        if (result) t.success();
        return result;
    } catch (const std::exception& e) {
        watch.busy=false;
        return PyErr_Format(PyExc_RuntimeError,"%s",e.what());
    }
}

PyObject* finish_observation(PyObject* obj,PyObject*) {
    auto& watch=*reinterpret_cast<Observer*>(obj)->state;
    if (watch.busy) return PyErr_Format(PyExc_BlockingIOError,"observation active");
    try {
        watch.closed=true;
        const auto& stats=watch.recorder.finish();
        std::ostringstream text;
        for (size_t i=0;i<watch.count;++i) workload::write_json(text,watch.events[i]);
        const auto lines=text.str();
        return Py_BuildValue("KKs#",static_cast<unsigned long long>(watch.call),
                             static_cast<unsigned long long>(stats.dropped),
                             lines.data(),static_cast<Py_ssize_t>(lines.size()));
    } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
      catch (const std::exception& e) { return PyErr_Format(PyExc_RuntimeError,"%s",e.what()); }
}
PyMethodDef observer_methods[] = {
    {"execute",observed_execute,METH_NOARGS,"Observe one bound CPU product."},
    {"finish",finish_observation,METH_NOARGS,"Close, drain and export bounded JSON Lines."},
    {}
};
