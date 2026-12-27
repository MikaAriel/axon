#pragma once
#include <Python.h>
#include <axon/memory/budget.hpp>

// Both the C++ contexts and the NumPy block pools retain the same native
// accounting domain. An exported view may outlive its Runtime.
using PythonBudget = std::shared_ptr<axon::memory::MemoryBudget>;
inline constexpr char python_budget_name[] = "axon._ManagedBudget";
inline PythonBudget* python_budget(PyObject* value) {
    return static_cast<PythonBudget*>(PyCapsule_GetPointer(value, python_budget_name));
}
