#pragma once

#include <axon/numeric.hpp>
#include <cublas_v2.h>
#include <cstdint>
#include <string>

#if __has_include(<cublasLt.h>)
#include <cublasLt.h>
#include <array>
#include <dlfcn.h>
#endif

namespace axon::detail {

// Prepared once per slot, including the choice of algorithm. Like cuBLAS and
// cuFFT handles, these objects are released under the owning CUDA context.
class LtGemm {
    const char* reason_ = "disabled";
    int candidates_{}, id_{-1};
    std::size_t workspace_{}, budget_{};
    unsigned slot_{}, alignment_{}, precision_{}, lda_{}, ldb_{}, ldc_{};
    std::uint32_t tile_{}, stages_{}, reduction_{}, swizzle_{}, custom_{};
    std::uint16_t inner_shape_{}, cluster_shape_{};
    std::int32_t split_k_{};
#if __has_include(<cublasLt.h>)
    // Resolve only through the cuBLAS already linked by this engine. It keeps
    // its cuBLASLt dependency loaded for the lifetime of the function table.
    struct Api {
        decltype(&cublasLtCreate) create{};
        decltype(&cublasLtDestroy) destroy{};
        decltype(&cublasLtMatrixLayoutCreate) layout{};
        decltype(&cublasLtMatrixLayoutDestroy) release_layout{};
        decltype(&cublasLtMatmulDescCreate) operation{};
        decltype(&cublasLtMatmulDescSetAttribute) set_operation{};
        decltype(&cublasLtMatmulDescDestroy) release_operation{};
        decltype(&cublasLtMatmulPreferenceCreate) preference{};
        decltype(&cublasLtMatmulPreferenceDestroy) release_preference{};
        decltype(&cublasLtMatmulPreferenceSetAttribute) set{};
        decltype(&cublasLtMatmulAlgoGetHeuristic) propose{};
        decltype(&cublasLtMatmulAlgoCheck) validate{};
        decltype(&cublasLtMatmulAlgoConfigGetAttribute) config{};
        decltype(&cublasLtMatmulAlgoCapGetAttribute) capability{};
        decltype(&cublasLtMatmul) run{};
        bool available{};

        Api() noexcept {
            Dl_info info{};
            if (!dladdr(reinterpret_cast<void*>(&cublasCreate), &info) || !info.dli_fname) return;
            auto* lib = dlopen(info.dli_fname, RTLD_LOCAL | RTLD_NOW | RTLD_NOLOAD);
            if (!lib) return;
            auto bind = [lib]<class F>(F& target, const char* symbol) {
                target = reinterpret_cast<F>(dlsym(lib, symbol));
                return target != nullptr;
            };
            available = bind(create, "cublasLtCreate") && bind(destroy, "cublasLtDestroy") &&
                bind(layout, "cublasLtMatrixLayoutCreate") && bind(release_layout, "cublasLtMatrixLayoutDestroy") &&
                bind(operation, "cublasLtMatmulDescCreate") && bind(release_operation, "cublasLtMatmulDescDestroy") &&
                bind(preference, "cublasLtMatmulPreferenceCreate") && bind(release_preference, "cublasLtMatmulPreferenceDestroy") &&
                bind(set, "cublasLtMatmulPreferenceSetAttribute") && bind(propose, "cublasLtMatmulAlgoGetHeuristic") &&
                bind(validate, "cublasLtMatmulAlgoCheck") && bind(config, "cublasLtMatmulAlgoConfigGetAttribute") &&
                bind(capability, "cublasLtMatmulAlgoCapGetAttribute") &&
                bind(run, "cublasLtMatmul");
            bind(set_operation, "cublasLtMatmulDescSetAttribute");
            dlclose(lib);
        }
    };

    const Api* api_{};
    cublasLtHandle_t handle_{};
    cublasLtMatmulDesc_t operation_{};
    cublasLtMatrixLayout_t left_{}, right_{}, dest_{};
    cublasLtMatmulAlgo_t algorithm_{};

    bool describe(const cublasLtMatmulAlgo_t& algo) noexcept {
        auto read = [&](cublasLtMatmulAlgoConfigAttributes_t key, auto& value) {
            std::size_t written{};
            return api_->config(&algo, key, &value, sizeof value, &written) == CUBLAS_STATUS_SUCCESS &&
                   written == sizeof value;
        };
        for (auto key : {CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES,
                         CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES}) {
            std::uint32_t minimum{};
            std::size_t written{};
            if (api_->capability(&algo, key, &minimum, sizeof minimum, &written) != CUBLAS_STATUS_SUCCESS ||
                written != sizeof minimum || minimum > alignment_) return false;
        }
        int id = -1;
        if (!read(CUBLASLT_ALGO_CONFIG_ID, id) || id < 0 ||
            !read(CUBLASLT_ALGO_CONFIG_TILE_ID, tile_) || !read(CUBLASLT_ALGO_CONFIG_STAGES_ID, stages_) ||
            !read(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, split_k_) ||
            !read(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, reduction_) ||
            !read(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, swizzle_) ||
            !read(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, custom_) ||
            !read(CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, inner_shape_) ||
            !read(CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, cluster_shape_)) return false;
        id_ = id;
        return true;
    }

    const char* select(const NumericOptions& op, unsigned requested, const void* bias, bool relu) noexcept {
        static const Api api;
        if (!api.available) return "unavailable";
        api_ = &api;
        const bool fp32 = op.precision == 32;
        const auto type = fp32 ? CUDA_R_32F : CUDA_R_64F;
        const auto compute = fp32 ? CUBLAS_COMPUTE_32F_PEDANTIC : CUBLAS_COMPUTE_64F_PEDANTIC;
        // Column-major descriptors for C.T = B.T A.T. Padded row strides
        // must stay attached to their original operands.
        if (api.create(&handle_) != CUBLAS_STATUS_SUCCESS ||
            api.operation(&operation_, compute, type) != CUBLAS_STATUS_SUCCESS ||
            api.layout(&left_, type, bias ? op.k : op.n, bias ? op.n : op.k, op.ldb) != CUBLAS_STATUS_SUCCESS ||
            api.layout(&right_, type, op.k, op.m, op.lda) != CUBLAS_STATUS_SUCCESS ||
            api.layout(&dest_, type, op.n, op.m, op.n) != CUBLAS_STATUS_SUCCESS)
            return "unsupported_layout";
        if (bias) {
            // Y = X W.T + b with W[N,K]. Read W as column-major W.T,
            // then transpose that first operand. Rows of Y.T index b.
            const auto trans = CUBLAS_OP_T;
            const auto epilogue = relu ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_BIAS;
            if (!api.set_operation ||
                api.set_operation(operation_, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof trans) != CUBLAS_STATUS_SUCCESS ||
                api.set_operation(operation_, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof epilogue) != CUBLAS_STATUS_SUCCESS ||
                api.set_operation(operation_, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof bias) != CUBLAS_STATUS_SUCCESS)
                return "unsupported_bias";
        }
        struct Preference {
            const Api& api;
            cublasLtMatmulPreference_t value{};
            ~Preference() { if (value) api.release_preference(value); }
        } pref{api};
        const std::uint64_t limit = budget_;
        if (api.preference(&pref.value) != CUBLAS_STATUS_SUCCESS ||
            api.set(pref.value, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &limit, sizeof limit) != CUBLAS_STATUS_SUCCESS) return "preference";
        // Default plans allow scalar-aligned row slices. A measured binding
        // can request more only if all operands and row strides permit it.
        const std::uint32_t alignment = alignment_;
        for (const auto property : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                                    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                                    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                                    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES})
            if (api.set(pref.value, property, &alignment, sizeof alignment) != CUBLAS_STATUS_SUCCESS)
                return "alignment";
        std::array<cublasLtMatmulHeuristicResult_t, 8> choices{};
        if (api.propose(handle_, operation_, left_, right_, dest_, dest_, pref.value,
                        int(choices.size()), choices.data(), &candidates_) != CUBLAS_STATUS_SUCCESS ||
            candidates_ <= 0 || candidates_ > int(choices.size())) return "no_candidates";
        // An indexed request must not silently pick the next candidate.
        if (requested > unsigned(candidates_)) return "candidate_unavailable";
        for (int i = requested ? int(requested - 1) : 0; i < (requested ? int(requested) : candidates_); ++i) {
            const auto& candidate = choices[i];
            if (candidate.state != CUBLAS_STATUS_SUCCESS || candidate.workspaceSize > limit) continue;
            cublasLtMatmulHeuristicResult_t checked{};
            if (api.validate(handle_, operation_, left_, right_, dest_, dest_, &candidate.algo, &checked) !=
                CUBLAS_STATUS_SUCCESS || checked.state != CUBLAS_STATUS_SUCCESS || checked.workspaceSize > limit)
                continue;
            if (!describe(candidate.algo)) continue;
            slot_ = i + 1;
            algorithm_ = candidate.algo;
            workspace_ = checked.workspaceSize;
            return requested ? "indexed" : "heuristic";
        }
        return requested ? "invalid_candidate" : "no_valid_algorithm";
    }
#endif

public:
    LtGemm() = default;
    LtGemm(const LtGemm&) = delete;
    LtGemm& operator=(const LtGemm&) = delete;
    bool ready() const noexcept { return id_ >= 0; }
    unsigned alignment() const noexcept { return alignment_; }
    std::size_t workspace() const noexcept { return workspace_; }

    void prepare(const NumericOptions& op, std::size_t budget, unsigned alignment, unsigned requested,
                 const void* bias = nullptr, bool relu = false) noexcept {
        budget_ = budget;
        alignment_ = alignment;
        precision_ = op.precision;
        lda_ = op.lda;
        ldb_ = op.ldb;
        ldc_ = op.n;
#if __has_include(<cublasLt.h>)
        reason_ = select(op, requested, bias, relu);
        if (!ready()) destroy();
#else
        (void)requested; (void)bias; (void)relu;
        reason_ = "not_built";
#endif
    }
#if __has_include(<cublasLt.h>)
    void destroy() noexcept {
        if (!api_) return;
        if (dest_) api_->release_layout(dest_);
        if (right_) api_->release_layout(right_);
        if (left_) api_->release_layout(left_);
        if (operation_) api_->release_operation(operation_);
        if (handle_) api_->destroy(handle_);
        api_ = nullptr;
    }

    template<class T>
    cublasStatus_t multiply(const T* a, const T* b, T* out, void* work, cudaStream_t stream) const {
        const T one{1}, zero{};
        return api_->run(handle_, operation_, &one, b, left_, a, right_, &zero, out, dest_, out, dest_,
                         &algorithm_, work, workspace_, stream);
    }
#else
    void destroy() noexcept {}
    template<class T>
    cublasStatus_t multiply(const T*, const T*, T*, void*, cudaStream_t) const {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
#endif
    std::string diagnostics() const {
        // Hashable, documented configuration only. The opaque vendor struct
        // contains implementation-private bytes that vary across preparations.
        std::string key;
        if (ready()) {
            for (auto value : {std::int64_t(id_), std::int64_t(tile_), std::int64_t(stages_),
                               std::int64_t(split_k_), std::int64_t(reduction_),
                               std::int64_t(swizzle_), std::int64_t(custom_),
                               std::int64_t(inner_shape_), std::int64_t(cluster_shape_)}) {
                if (!key.empty()) key += '-';
                key += std::to_string(value);
            }
        }
        return std::string("{\"backend\":\"") + (ready() ? "cublaslt" : "cublas") +
            "\",\"algorithm\":" + std::to_string(id_) + ",\"reason\":\"" + reason_ +
            "\",\"workspace_bytes\":" + std::to_string(workspace_) +
            ",\"candidates\":" + std::to_string(candidates_) +
            ",\"slot\":" + std::to_string(slot_) + ",\"budget_bytes\":" + std::to_string(budget_) +
            ",\"alignment_bytes\":" + std::to_string(alignment_) +
            ",\"lda\":" + std::to_string(lda_) + ",\"ldb\":" + std::to_string(ldb_) +
            ",\"ldc\":" + std::to_string(ldc_) +
            ",\"compute\":\"" + (precision_ == 32 ? "f32_pedantic" : precision_ == 64 ? "f64_pedantic" : "") +
            "\",\"tile\":" + std::to_string(tile_) + ",\"stages\":" + std::to_string(stages_) +
            ",\"split_k\":" + std::to_string(split_k_) + ",\"reduction\":" + std::to_string(reduction_) +
            ",\"swizzle\":" + std::to_string(swizzle_) + ",\"custom\":" + std::to_string(custom_) +
            ",\"inner_shape\":" + std::to_string(inner_shape_) +
            ",\"cluster_shape\":" + std::to_string(cluster_shape_) +
            ",\"config_key\":\"" + key + "\"}";
    }
};

} // namespace axon::detail
