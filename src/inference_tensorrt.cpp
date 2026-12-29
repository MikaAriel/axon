#include "inference_trt_slot.hpp"
#include "inference_session_detail.hpp"

#include <NvInferRuntime.h>
#include <cuda.h>
#include <openssl/sha.h>
#include <array>
#include <fstream>
#include <sstream>

#if NV_TENSORRT_MAJOR != 10 || NV_TENSORRT_MINOR < 4
#error "AXON TensorRT requires TensorRT 10.4 or newer in the 10.x series"
#endif

namespace axon::inference {
namespace {
struct Logger final : nvinfer1::ILogger {
    // Never forward arbitrary engine metadata or path names to diagnostics.
    void log(Severity, const char*) noexcept override {}
};
Logger logger;

struct Current {
    explicit Current(CUcontext ctx) {
        if (cuCtxPushCurrent(ctx)!=CUDA_SUCCESS) throw std::runtime_error("TensorRT CUDA context unavailable");
    }
    ~Current() {
        CUcontext previous{};
        cuCtxPopCurrent(&previous);
    }
};

std::vector<std::byte> read_plan(const std::filesystem::path& path,std::string_view expected) {
    if (expected.size()!=64 || expected.find_first_not_of("0123456789abcdef")!=expected.npos)
        throw std::invalid_argument("expected lowercase TensorRT plan SHA-256");
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    const auto n=f.tellg();
    if (n<=0 || std::uint64_t(n)>(1u<<30)) throw std::invalid_argument("empty, missing or oversized TensorRT plan");
    std::vector<std::byte> data(static_cast<std::size_t>(n));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(data.data()),n) || f.peek()!=EOF)
        throw std::runtime_error("TensorRT plan read failed");
    std::array<unsigned char,SHA256_DIGEST_LENGTH> digest;
    if (!SHA256(reinterpret_cast<const unsigned char*>(data.data()),data.size(),digest.data()))
        throw std::runtime_error("TensorRT plan digest unavailable");
    constexpr char hex[]="0123456789abcdef";
    for (std::size_t i=0;i<digest.size();++i)
        if (expected[2*i]!=hex[digest[i]>>4] || expected[2*i+1]!=hex[digest[i]&15])
            throw std::invalid_argument("TensorRT plan digest mismatch");
    return data;
}

ArrayContext arrays_on_idle_device(std::size_t device_bytes,std::size_t pinned_bytes) {
    Goal g;
    g.cuda_idle=true;
    g.device_bytes=device_bytes;
    g.pinned_bytes=pinned_bytes;
    const auto h=detail::detect_machine({},g,true);
    if (!h.cuda) throw std::runtime_error(h.cuda_reason);
    if (getInferLibMajorVersion()!=10 || getInferLibMinorVersion()!=NV_TENSORRT_MINOR)
        throw std::runtime_error("TensorRT runtime and SDK major/minor mismatch");
    if (h.major==7 && h.minor==0 && getInferLibMinorVersion()>4)
        throw std::runtime_error("SM70 requires TensorRT 10.4");
    RuntimeOptions config;
    config.optimization=Optimization::manual;
    config.backend=Parallel::serial;
    config.max_threads=1;
    config.numeric_only=true;
    config.calibration_budget_bytes=0;
    Runtime rt(config);
    rt.initialize();
    return rt.arrays({.device=0,.pinned_bytes=pinned_bytes,.device_bytes=device_bytes});
}
} // namespace

struct TensorRTSlot::State {
    ArrayContext arrays;
    CUstream stream;
    CUcontext ctx{};
    std::string digest;
    Array x,y,workspace;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> execution;
    detail::TrtSubmission slot;

    State(std::string_view hash,std::size_t device_bytes,std::size_t pinned_bytes)
        : arrays(arrays_on_idle_device(device_bytes,pinned_bytes)),
          stream(reinterpret_cast<CUstream>(arrays.stream(0))), digest(hash) {
        if (!stream || cuStreamGetCtx(stream,&ctx)!=CUDA_SUCCESS || !ctx)
            throw std::runtime_error("TensorRT stream context unavailable");
    }
    void prepare(std::span<const std::byte> data) {
        Current current(ctx);
        using namespace nvinfer1;
        runtime.reset(createInferRuntime(logger));
        if (!runtime) throw std::runtime_error("cannot create TensorRT runtime");
        engine.reset(runtime->deserializeCudaEngine(data.data(),data.size()));
        if (!engine) throw std::runtime_error("TensorRT plan incompatible or invalid");
        if (engine->getNbIOTensors()!=2 || engine->getNbOptimizationProfiles()!=1 ||
            engine->getNbAuxStreams()!=0 || engine->getStreamableWeightsSize()!=0)
            throw std::invalid_argument("expected one TensorRT profile, two I/O tensors, no auxiliary streams or streaming");
        execution.reset(engine->createExecutionContext(ExecutionContextAllocationStrategy::kUSER_MANAGED));
        if (!execution) throw std::runtime_error("TensorRT execution context creation failed");
        const auto bytes=engine->getDeviceMemorySizeV2();
        if (bytes<0 || bytes>PTRDIFF_MAX-3) throw std::length_error("TensorRT workspace overflow");
        if (bytes) {
            const auto words=std::size_t(bytes+3)/4;
            workspace=arrays.empty({nullptr,0,1,words,words,32,0,0,1});
            if (reinterpret_cast<std::uintptr_t>(workspace.descriptor().data)%256)
                throw std::runtime_error("TensorRT workspace alignment");
            execution->setDeviceMemoryV2(workspace.descriptor().data,bytes);
        }
        for (int i=0;i<2;++i) {
            const auto name=engine->getIOTensorName(i);
            if (!name) throw std::invalid_argument("missing TensorRT tensor name");
            const auto dims=engine->getTensorShape(name), strides=execution->getTensorStrides(name);
            if (dims.nbDims!=2 || strides.nbDims!=2) throw std::invalid_argument("TensorRT rank mismatch");
            const auto s=detail::TrtTensor{dims.nbDims,dims.d[0],dims.d[1],strides.d[0],strides.d[1],
                engine->getTensorLocation(name)==TensorLocation::kDEVICE,
                engine->getTensorDataType(name)==DataType::kFLOAT,
                engine->getTensorFormat(name)==TensorFormat::kLINEAR,
                engine->getTensorVectorizedDim(name)!=-1,engine->isShapeInferenceIO(name)}.checked();
            const auto mode=engine->getTensorIOMode(name);
            if (mode!=TensorIOMode::kINPUT && mode!=TensorIOMode::kOUTPUT)
                throw std::invalid_argument("unknown TensorRT binding");
            auto& target=mode==TensorIOMode::kINPUT ? x : y;
            if (target) throw std::invalid_argument("expected one TensorRT input and one output");
            target=arrays.empty({nullptr,0,s.rows,s.cols,s.cols,32,0,0,1});
            if (!execution->setTensorAddress(name,target.descriptor().data))
                throw std::runtime_error("TensorRT I/O binding failed");
        }
        detail::trt_ranges(x.descriptor(),y.descriptor(),256);
        if (workspace) {
            detail::trt_ranges(x.descriptor(),workspace.descriptor(),256);
            detail::trt_ranges(y.descriptor(),workspace.descriptor(),256);
        }
        // A fresh allocation contains no result. The first successful run
        // publishes generation one. A producer must write the input as well.
        for (auto* a:{&x,&y}) {
            int status;
            auto initial=a->try_write(status);
            if (!initial) throw NumericError(status,"cannot initialize TensorRT binding");
        }
    }
    void run(const Array* input,Array* output) {
        if (input) {
            detail::trt_host(arrays,*input,x);
            detail::trt_host(arrays,*output,y);
            detail::trt_ranges(input->descriptor(),output->descriptor(),alignof(float));
            if (!input->generation()) throw std::invalid_argument("unwritten TensorRT host input");
        }
        Current current(ctx);
        slot.execute(input ? *input : x,x,y,output,[&]() noexcept {
            if (input && cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(x.descriptor().data),
                    input->descriptor().data,x.descriptor().bytes,stream)!=CUDA_SUCCESS) return false;
            if (!execution->enqueueV3(stream)) return false;
            return !output || cuMemcpyDtoHAsync(output->descriptor().data,
                reinterpret_cast<CUdeviceptr>(y.descriptor().data),y.descriptor().bytes,stream)==CUDA_SUCCESS;
        },[&]() noexcept { return cuStreamSynchronize(stream)==CUDA_SUCCESS; });
    }
};

// If the driver cannot establish completion even on teardown, permanently
// quarantine that slot and its array leases until process exit.
void TensorRTSlot::Dispose::operator()(State* state) const noexcept {
    if (!state || cuCtxPushCurrent(state->ctx)!=CUDA_SUCCESS) return;
    if (!state->slot.uncertain() || cuStreamSynchronize(state->stream)==CUDA_SUCCESS) {
        state->slot.drained();
        // Retain the AXON context through the matching CUDA pop.
        auto arrays=state->arrays;
        delete state;
        CUcontext previous{};
        cuCtxPopCurrent(&previous);
        return;
    }
    CUcontext previous{};
    cuCtxPopCurrent(&previous);
}

TensorRTSlot::TensorRTSlot(State* state) noexcept : state_(state) {}
TensorRTSlot TensorRTSlot::load(const std::filesystem::path& plan,std::string_view sha256,
                               std::size_t device_bytes,std::size_t pinned_bytes) {
    auto data=read_plan(plan,sha256);
    TensorRTSlot result(new State(sha256,device_bytes,pinned_bytes));
    result.state_->prepare(data);
    return result;
}
ArrayContext TensorRTSlot::arrays() const { return state_->arrays; }
Array TensorRTSlot::input() const { return state_->x; }
Array TensorRTSlot::output() const { return state_->y; }
void TensorRTSlot::run() { state_->run(nullptr,nullptr); }
void TensorRTSlot::run_pinned(const Array& x,Array& y) { state_->run(&x,&y); }
std::string TensorRTSlot::diagnostics() const {
    std::ostringstream out;
    out << R"({"kind":"tensorrt","plan_sha256":")" << state_->digest
        << R"(","version":")" << getInferLibMajorVersion() << '.' << getInferLibMinorVersion()
        << '.' << getInferLibPatchVersion() << R"(","device":0,"slots":1,"input_bytes":)"
        << state_->x.descriptor().bytes << R"(,"output_bytes":)" << state_->y.descriptor().bytes
        << R"(,"workspace_bytes":)" << state_->workspace.descriptor().bytes
        << R"(,"failed":)" << std::boolalpha << state_->slot.failed() << '}';
    return out.str();
}
} // namespace axon::inference
