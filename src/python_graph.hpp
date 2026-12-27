#pragma once
#include <Python.h>

// Borrowed from immutable plan types retained in the graph's owner tuple.
// Only run() is called without the GIL. Use the same busy flag as execute().
struct AxonPythonStep {
    void* state;
    bool* running;
    PyObject* output;
    bool (*ready)(const void*);
    int (*run)(void*) noexcept;
};

int axon_python_register_fft(PyObject* module, PyObject** fft_type);
AxonPythonStep axon_python_fft_step(PyObject* plan);
