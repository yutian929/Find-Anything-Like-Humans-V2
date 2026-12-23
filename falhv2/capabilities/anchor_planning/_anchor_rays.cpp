// Float64 slab tests for the planner's existing sampled rays. No NumPy ABI dependency.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {
constexpr double miss = std::numeric_limits<double>::infinity();

inline double entry(const double *origin, const double *ray, const double *lo, const double *hi) {
    double near = 0., far = miss;
    for (int k = 0; k < 3; ++k) {
        if (std::abs(ray[k]) < 1e-12) {
            if (origin[k] < lo[k] || origin[k] > hi[k]) return miss;
            continue;
        }
        double a = (lo[k] - origin[k]) / ray[k];
        double b = (hi[k] - origin[k]) / ray[k];
        near = std::max(near, std::min(a, b));
        far = std::min(far, std::max(a, b));
        if (far < near) return miss;
    }
    return near;
}

// At parameter t in [0,1], rays to the target fill the scaled interval
// O+t*(target-O) on each axis. A blocker must overlap at a common t.
// This broad phase is conservative. Exact hit depths are still tested below.
inline bool may_block(const double *o, const double *tl, const double *th,
                      const double *lo, const double *hi) {
    double begin = 0., end = 1.;
    for (int k = 0; k < 3; ++k) {
        double a = tl[k] - o[k], b = th[k] - o[k];
        double l = lo[k] - o[k] - 1e-9, h = hi[k] - o[k] + 1e-9;
        if (l > std::max(0., b) || h < std::min(0., a)) return false;
        if (l > 0.) begin = std::max(begin, l/b);
        if (h < 0.) begin = std::max(begin, h/a);
        if (a > 0.) end = std::min(end, h/a);
        if (b < 0.) end = std::min(end, l/b);
        if (begin > end + 1e-12) return false;
    }
    return true;
}

struct Buffer {
    Py_buffer buf{};
    ~Buffer() { if (buf.obj) PyBuffer_Release(&buf); }
    bool get(PyObject *obj, const char *format, int dim) {
        if (PyObject_GetBuffer(obj, &buf, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) return false;
        const bool real = format[0] == 'd';
        if (buf.ndim != dim || !buf.format || std::strcmp(buf.format, format) ||
            buf.itemsize != (real ? 8 : 1) ||
            (real && reinterpret_cast<uintptr_t>(buf.buf) % alignof(double))) {
            PyErr_SetString(PyExc_ValueError, "Invalid ray buffer dimensions, format or alignment");
            return false;
        }
        return true;
    }
    const double *values() const { return static_cast<const double *>(buf.buf); }
    const unsigned char *bits() const { return static_cast<const unsigned char *>(buf.buf); }
};

PyObject *trace(PyObject *, PyObject *args) {
    int target;
    PyObject *a, *b, *c, *d, *e;
    if (!PyArg_ParseTuple(args, "iOOOOO", &target, &a, &b, &c, &d, &e)) return nullptr;
    Buffer lo, hi, origins, rays, inside;
    if (!lo.get(a, "d", 2) || !hi.get(b, "d", 2) || !origins.get(c, "d", 2) ||
        !rays.get(d, "d", 3) || !inside.get(e, "?", 2)) return nullptr;
    const Py_ssize_t boxes = lo.buf.shape[0], poses = origins.buf.shape[0], n = rays.buf.shape[1];
    if (target < 0 || target >= boxes || boxes > INT32_MAX || lo.buf.shape[1] != 3 ||
        hi.buf.shape[0] != boxes || hi.buf.shape[1] != 3 || origins.buf.shape[1] != 3 ||
        rays.buf.shape[0] != poses || rays.buf.shape[2] != 3 ||
        inside.buf.shape[0] != poses || inside.buf.shape[1] != n) {
        PyErr_SetString(PyExc_ValueError, "Incompatible ray or box shapes");
        return nullptr;
    }
    auto *indices = static_cast<Py_ssize_t *>(PyMem_Calloc(boxes, sizeof(Py_ssize_t)));
    if (!indices) return PyErr_NoMemory();
    PyObject *out = PyBytes_FromStringAndSize(nullptr, poses * n * sizeof(int32_t));
    if (!out) { PyMem_Free(indices); return nullptr; }
    char *result = PyBytes_AS_STRING(out);
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t p = 0; p < poses; ++p) {
        const double *origin = origins.values() + 3*p;
        Py_ssize_t count = 0;
        for (Py_ssize_t j = 0; j < boxes; ++j)
            if (j != target && may_block(origin, lo.values()+3LL*target, hi.values()+3LL*target,
                                          lo.values()+3*j, hi.values()+3*j)) indices[count++] = j;
        for (Py_ssize_t index = p*n; index < (p+1)*n; ++index) {
            int32_t blocker = -2;  // outside the framed target
            if (inside.bits()[index]) {
                const double *ray = rays.values() + 3*index;
                double nearest = entry(origin, ray, lo.values()+3LL*target, hi.values()+3LL*target);
                if (nearest < miss) {
                    blocker = -1;  // target is the nearest hit
                    for (Py_ssize_t i = 0; i < count; ++i) {
                        const Py_ssize_t j = indices[i];
                        const double hit = entry(origin, ray, lo.values()+3*j, hi.values()+3*j);
                        if (hit < nearest - 1e-6) {
                            nearest = hit;
                            blocker = static_cast<int32_t>(j);
                        }
                    }
                }
            }
            std::memcpy(result + sizeof(blocker)*index, &blocker, sizeof(blocker));
        }
    }
    Py_END_ALLOW_THREADS
    PyMem_Free(indices);
    return out;
}
PyMethodDef methods[] = {{"trace", trace, METH_VARARGS, "Trace sampled target rays."}, {nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_anchor_rays", nullptr, -1, methods};
} // namespace
PyMODINIT_FUNC PyInit__anchor_rays() { return PyModule_Create(&module); }
