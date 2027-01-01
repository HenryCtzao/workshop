// ONNX Runtime C API via a checked, absolute library path. No image codecs.
// Input on stdin: one or more consecutive 384x144 grayscale uint8 frames.
// One JSON line per frame. Timing wraps only OrtApi::Run.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <io.h>
#include <fcntl.h>
using PathChar = wchar_t;
#else
#include <dlfcn.h>
using PathChar = char;
#endif
#include "onnxruntime_c_api.h"

namespace {
constexpr int H = 384, W = 144, N = H * W;
const OrtApi* load(const PathChar* path) {
#ifdef _WIN32
    auto lib = LoadLibraryExW(path, nullptr,
              LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!lib) throw std::runtime_error("Cannot load ONNX Runtime DLL");
    auto entry = reinterpret_cast<decltype(&OrtGetApiBase)>(GetProcAddress(lib, "OrtGetApiBase"));
#else
    if (path[0] != '/') throw std::runtime_error("Expected an absolute library path");
    auto lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) throw std::runtime_error(dlerror());
    auto entry = reinterpret_cast<decltype(&OrtGetApiBase)>(dlsym(lib, "OrtGetApiBase"));
#endif
    if (!entry) throw std::runtime_error("OrtGetApiBase unavailable");
    auto api = entry()->GetApi(ORT_API_VERSION);
    if (!api) throw std::runtime_error("ONNX Runtime version mismatch");
    return api; // library remains loaded for the lifetime of this process
}

void run(const OrtApi& api, const PathChar* model_path, double threshold) {
    auto check = [&](OrtStatus* err) {
        if (err) {
            auto failure = std::runtime_error(api.GetErrorMessage(err));
            api.ReleaseStatus(err);
            throw failure;
        }
    };
    OrtEnv* env = nullptr;
    check(api.CreateEnv(ORT_LOGGING_LEVEL_WARNING, "inspection", &env));
    std::unique_ptr<OrtEnv,decltype(api.ReleaseEnv)> environment(env, api.ReleaseEnv);
    OrtSessionOptions* opts = nullptr;
    check(api.CreateSessionOptions(&opts));
    std::unique_ptr<OrtSessionOptions,decltype(api.ReleaseSessionOptions)> options(opts, api.ReleaseSessionOptions);
    check(api.SetIntraOpNumThreads(opts, 1));
    check(api.SetInterOpNumThreads(opts, 1));
    check(api.SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL));
    OrtSession* session = nullptr;
    check(api.CreateSession(env, model_path, opts, &session));
    std::unique_ptr<OrtSession,decltype(api.ReleaseSession)> owner(session, api.ReleaseSession);
    OrtMemoryInfo* info = nullptr;
    check(api.CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &info));
    std::unique_ptr<OrtMemoryInfo,decltype(api.ReleaseMemoryInfo)> memory(info, api.ReleaseMemoryInfo);
    const int64_t dims[] = {1,1,H,W};
    auto tensor = [&](float* data) {
        OrtValue* value = nullptr;
        check(api.CreateTensorWithDataAsOrtValue(info, data, N*sizeof(float), dims, 4,
                                                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &value));
        return std::unique_ptr<OrtValue,decltype(api.ReleaseValue)>(value, api.ReleaseValue);
    };
    std::vector<unsigned char> raw(N);
    std::vector<float> input(N), output(N);
    auto x = tensor(input.data());
    auto y = tensor(output.data());
    const OrtValue* inputs[]{x.get()};
    OrtValue* outputs[]{y.get()};
    const char* in_names[]{"gray"};
    const char* out_names[]{"logits"};
    int index = 0;
    while (true) {
        size_t count = std::fread(raw.data(), 1, N, stdin);
        if (std::ferror(stdin)) throw std::runtime_error("Input read failure");
        if (!count) break;
        if (count != N) throw std::runtime_error("Truncated input frame");
        std::copy(raw.begin(), raw.end(), input.begin());
        auto start = std::chrono::steady_clock::now();
        auto status = api.Run(session, nullptr, in_names, inputs, 1, out_names, 1, outputs);
        auto stop = std::chrono::steady_clock::now();
        check(status);
        double us = std::chrono::duration<double, std::micro>(stop-start).count();
        int pixels = 0;
        for (float v : output) {
            if (!std::isfinite(v)) throw std::runtime_error("Non-finite logits");
            pixels += (v >= 0.0f);
        }
        // ORT overwrites the supplied buffer at the next call.
        std::nth_element(output.begin(), output.end()-24, output.end());
        double score = std::accumulate(output.end()-24, output.end(), 0.0)/24.0;
        if (std::printf("{\"index\":%d,\"score\":%.17g,\"alarm\":%d,\"review\":%d,\"pixels\":%d,\"us\":%.3f}\n",
                        index++, score, int(score >= threshold), int(std::abs(score-threshold) <= 0.002), pixels, us) < 0)
            throw std::runtime_error("Cannot write output");
        std::fflush(stdout);
    }
    if (!index) throw std::runtime_error("No frames");
}
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    _setmode(_fileno(stdin), _O_BINARY);
#else
int main(int argc, char** argv) {
#endif
    try {
        if (argc != 4) throw std::runtime_error("Usage: edge RUNTIME_LIBRARY MODEL CUTOFF < frames.bin");
        PathChar* end = nullptr;
#ifdef _WIN32
        double threshold = std::wcstod(argv[3], &end);
#else
        double threshold = std::strtod(argv[3], &end);
#endif
        if (!std::isfinite(threshold) || end == argv[3] || *end)
            throw std::runtime_error("Invalid cutoff");
        run(*load(argv[1]), argv[2], threshold);
        return 0;
    } catch (const std::exception& problem) {
        std::fprintf(stderr, "%s\n", problem.what());
        return 2;
    }
}
