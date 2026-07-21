#pragma once

#include <ATen/Tensor.h>
#include <vector>
#include <cstdlib>
#include <cstdint>
#include <pybind11/pybind11.h>
namespace py = pybind11;

#include "../graph.cuh"

struct BC_LinearFP16
{
    at::Tensor weight;
    c10::optional<at::Tensor> bias;

    BC_LinearFP16
    (
        at::Tensor _weight,
        c10::optional<at::Tensor> _bias
    ) :
        weight(std::move(_weight)),
        bias(std::move(_bias))
    {}

    void run_gr(const at::Tensor& x, at::Tensor& y, Graph* graph);
    void run(const at::Tensor& x, at::Tensor& y);
    // void run_cublas(const at::Tensor& x, at::Tensor& y);
};

struct BC_LinearEXL3
{
    at::Tensor trellis;
    at::Tensor suh;
    at::Tensor svh;
    int K;
    c10::optional<at::Tensor> bias;
    bool mcg;
    bool mul1;
    at::Tensor xh;
    bool use_gemv_bsz1;
    bool use_gemv_m2;
    bool use_gemv_m3;

    BC_LinearEXL3
    (
        at::Tensor _trellis,
        at::Tensor _suh,
        at::Tensor _svh,
        int _K,
        c10::optional<at::Tensor> _bias,
        bool _mcg,
        bool _mul1,
        at::Tensor _xh
    ) :
        trellis(std::move(_trellis)),
        suh(std::move(_suh)),
        svh(std::move(_svh)),
        K(_K),
        bias(std::move(_bias)),
        mcg(_mcg),
        mul1(_mul1),
        xh(std::move(_xh)),
        use_gemv_bsz1([]{
            const char* e = std::getenv("EXL3_GEMV_BSZ1");
            return e && e[0] != '0';
        }()),
        use_gemv_m2([]{
            const char* e = std::getenv("EXL3_GEMV_M2");
            return !e || e[0] != '0';
        }()),
        use_gemv_m3([]{
            const char* e = std::getenv("EXL3_GEMV_M3");
            return !e || e[0] != '0';
        }())
    {}

    void run_gr(const at::Tensor& x, at::Tensor& y, Graph* graph);
    void run(const at::Tensor& x, at::Tensor& y);
    at::Tensor run_alloc(const at::Tensor& x, int64_t out_features, bool output_fp32);
    uintptr_t xh_data_ptr() const { return reinterpret_cast<uintptr_t>(xh.data_ptr()); }
};
