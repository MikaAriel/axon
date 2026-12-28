// Optional offline baseline. Compile against the exact headers for the installed
// llama.cpp libraries. One process runs a single synthetic prompt, without warmup.
#include <llama.h>
#include <ggml-backend.h>

#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr int generated = 16;

void require(bool ok, const char* error) {
    if (!ok) throw std::runtime_error(error);
}

struct Options {
    const char* model{};
    const char* backends{};
    const char* cuda{};
    std::string digest;
    int layers{}, input{}, trial{}, threads{1};
};

int number(std::string_view s, int low, int high) {
    int n{};
    const auto end = s.data() + s.size();
    const auto parsed = std::from_chars(s.data(), end, n);
    require(parsed.ec == std::errc{} && parsed.ptr == end && low <= n && n <= high, "invalid number");
    return n;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i += 2) {
        require(i + 1 < argc, "missing argument");
        const std::string_view key = argv[i];
        const auto* value = argv[i+1];
        if (key == "--model") o.model = value;
        else if (key == "--backends") o.backends = value;
        else if (key == "--cuda") o.cuda = value;
        else if (key == "--gpu-layers") o.layers = number(value, 0, 128);
        else if (key == "--threads") o.threads = number(value, 1, 8);
        else if (key == "--trial") o.trial = number(value, 1, 3);
        else if (key == "--input-tokens") o.input = number(value, 32, 128);
        else if (key == "--model-sha256") {
            o.digest = value;
            require(o.digest.size() == 64 && o.digest.find_first_not_of("0123456789abcdef") ==
                    std::string::npos, "expected a lowercase SHA-256 digest");
        } else throw std::runtime_error("unknown option");
    }
    require(o.model && o.backends && o.trial && (o.input == 32 || o.input == 128),
            "require --model FILE --backends DIR --trial 1..3 --input-tokens 32|128");
    require(!o.cuda || o.layers, "--cuda requires positive --gpu-layers");
    return o;
}

std::atomic<int> reported_layers{-1};
void log_message(ggml_log_level, const char* text, void*) {
    if (const auto* at = std::strstr(text, "offloaded ")) {
        int count{}, total{};
        if (std::sscanf(at, "offloaded %d/%d", &count, &total) == 2 && count >= 0 && total >= count)
            reported_layers = count;
    }
    std::fputs(text, stderr); // Keep all loader diagnostics out of the JSON.
}

struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};

ggml_backend_dev_t device(const Options& o) {
    ggml_backend_load_all_from_path(o.backends);
    require(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), "CPU backend unavailable");
    if (!o.layers) return nullptr;
    ggml_backend_dev_t gpu{};
    if (o.cuda) {
        auto reg = ggml_backend_load(o.cuda);
        require(reg && ggml_backend_reg_dev_count(reg), "CUDA plugin unavailable");
        gpu = ggml_backend_reg_dev_get(reg, 0);
    } else {
        gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    }
    require(gpu && ggml_backend_dev_type(gpu) == GGML_BACKEND_DEVICE_TYPE_GPU, "GPU unavailable");
    return gpu;
}

std::size_t free_bytes(ggml_backend_dev_t gpu) {
    std::size_t available{}, total{};
    if (gpu) ggml_backend_dev_memory(gpu, &available, &total);
    return available;
}

auto ns(Clock::time_point start, Clock::time_point stop) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
}

template<class Values> void array(const char* key, const Values& values) {
    std::cout << ",\"" << key << "\":[";
    bool first = true;
    for (auto value : values) {
        if (!first) std::cout << ',';
        std::cout << value;
        first = false;
    }
    std::cout << ']';
}

void benchmark(const Options& o, Clock::time_point start) {
    llama_log_set(log_message, nullptr);
    auto gpu = device(o);
    Backend backend;
    const auto before = free_bytes(gpu);
    ggml_backend_dev_t devices[]{gpu, nullptr};
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = o.layers;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.devices = devices;
    mp.main_gpu = 0;
    const auto load_start = Clock::now();
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(o.model, mp), llama_model_free);
    require(model != nullptr, "model loading failed");
    const auto loaded = Clock::now();
    const auto* vocab = llama_model_get_vocab(model.get());
    require(vocab, "missing vocabulary");
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = o.threads;
    cp.offload_kqv = cp.op_offload = gpu != nullptr;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    require(ctx && llama_n_ctx(ctx.get()) >= unsigned(o.input + generated) &&
            llama_n_ctx(ctx.get()) <= 512, "invalid context");
    llama_synchronize(ctx.get());
    const auto ready = free_bytes(gpu);
    const auto request = Clock::now();

    std::string text = "Continue this sequence of integers.\n";
    for (int i = 0; i < o.input; ++i) text += " " + std::to_string(i);
    std::vector<llama_token> tokens(text.size() + 8);
    const int count = llama_tokenize(vocab, text.data(), int(text.size()), tokens.data(),
                                     int(tokens.size()), true, false);
    require(count >= o.input, "prompt too short");
    tokens.resize(o.input);
    const auto tokenized = Clock::now();
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
        llama_sampler_init_greedy(), llama_sampler_free);
    require(sampler != nullptr, "sampler creation failed");
    std::array<llama_token, generated> output{};
    std::array<long long, generated> eval_ns{}, interval_ns{};
    std::array<char, 4096> piece{};
    int bytes{}, eog{};
    auto previous = request;
    for (int i = 0; i < generated; ++i) {
        const auto batch = i ? llama_batch_get_one(&output[i-1], 1)
                             : llama_batch_get_one(tokens.data(), o.input);
        const auto begin = Clock::now();
        require(llama_decode(ctx.get(), batch) == 0, "decode failed");
        llama_synchronize(ctx.get());
        eval_ns[i] = ns(begin, Clock::now());
        auto token = llama_sampler_sample(sampler.get(), ctx.get(), -1);
        require(token >= 0 && token < llama_vocab_n_tokens(vocab), "invalid sampled token");
        output[i] = token;
        const int length = llama_token_to_piece(vocab, token, piece.data(), int(piece.size()), 0, true);
        require(length >= 0, "token conversion failed");
        bytes += length;
        eog += llama_vocab_is_eog(vocab, token); // Fixed work even when EOG appears.
        const auto now = Clock::now();
        interval_ns[i] = ns(previous, now);
        previous = now;
    }
    const auto after = free_bytes(gpu);
    const auto request_ns = ns(request, previous);
    const auto cold_ns = ns(start, previous);
    const auto decode_ns = request_ns - interval_ns[0];
    require(eval_ns[0] > 0 && decode_ns > 0, "timer unavailable");
    char arch[64]{};
    const int size = llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch));
    require(size > 0 && size < int(sizeof(arch)) && std::string_view(arch).find_first_not_of(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == std::string_view::npos,
        "invalid architecture");
    std::cout << std::setprecision(12)
              << "{\"schema\":\"llama-baseline-v1\",\"trial\":" << o.trial
              << ",\"model_sha256_declared\":" << (o.digest.empty() ? "null" : "\"" + o.digest + "\"")
              << ",\"architecture\":\"" << arch << "\",\"ftype\":" << llama_model_ftype(model.get())
              << ",\"parameters\":" << llama_model_n_params(model.get())
              << ",\"model_tensor_bytes\":" << llama_model_size(model.get())
              << ",\"layers\":" << llama_model_n_layer(model.get())
              << ",\"gpu_layers_requested\":" << o.layers
              << ",\"gpu_layers_reported\":" << (reported_layers < 0 ? "null" : std::to_string(reported_layers.load()))
              << ",\"gpu_free_before_bytes\":" << before << ",\"gpu_free_ready_bytes\":" << ready
              << ",\"gpu_free_after_bytes\":" << after
              << ",\"threads\":" << o.threads << ",\"ctx\":" << llama_n_ctx(ctx.get())
              << ",\"batch\":" << llama_n_batch(ctx.get()) << ",\"ubatch\":" << llama_n_ubatch(ctx.get())
              << ",\"sampler\":\"greedy\",\"seed\":0,\"seed_applied\":false,\"warmups\":0"
              << ",\"input_tokens\":" << o.input << ",\"output_tokens\":" << generated
              << ",\"piece_bytes\":" << bytes << ",\"eog_count\":" << eog
              << ",\"backend_ns\":" << ns(start, load_start) << ",\"load_ns\":" << ns(load_start, loaded)
              << ",\"context_ns\":" << ns(loaded, request) << ",\"setup_ns\":" << ns(start, request)
              << ",\"tokenization_ns\":" << ns(request, tokenized)
              << ",\"prefill_ns\":" << eval_ns[0] << ",\"ttft_ns\":" << interval_ns[0]
              << ",\"cold_ttft_ns\":" << ns(start, request) + interval_ns[0]
              << ",\"decode_ns\":" << decode_ns << ",\"request_ns\":" << request_ns
              << ",\"cold_e2e_ns\":" << cold_ns
              << ",\"prefill_tps\":" << o.input * 1e9 / eval_ns[0]
              << ",\"decode_tps\":" << (generated - 1) * 1e9 / decode_ns
              << ",\"request_tps\":" << generated * 1e9 / request_ns
              << ",\"cold_e2e_tps\":" << generated * 1e9 / cold_ns;
    array("eval_ns", eval_ns);
    array("token_interval_ns", interval_ns);
    array("input_ids", tokens);
    array("output_ids", output);
    std::cout << "}\n";
}
}  // namespace

int main(int argc, char** argv) {
    const auto start = Clock::now();
    try { benchmark(parse(argc, argv), start); }
    catch (const std::runtime_error& error) {
        std::fprintf(stderr, "llama baseline failed: %s\n", error.what());
        return 1;
    }
}
