// Vision encoder check (CPU, no GPU): the extension's preprocessing and
// encoder on ggml's CPU backend against the rows llama.cpp's mtmd computes for
// the same image (tests/reference/image_embd.cpp).
//
// Usage: vision_check MMPROJ exact|close [fa] IMAGE.ppm MAX_TOKENS REF.f32 [IMAGE.ppm MAX_TOKENS REF.f32 ...]
//   exact: linked against the reference's own ggml, so only the graph and the
//     preprocessing can differ: the rows must be identical (relative L2 <= 1e-6).
//   close: on the vendored ggml, whose CPU kernels differ from the reference
//     build's (AVX512-BF16 instead of llamafile's sgemm): the smallest per-row
//     cosine must be >= 0.998 and the relative L2 error <= 2e-2 (MiniMax's
//     bounds; MiMo's measured values are in the log of the commit that set them).
// Exits non-zero when a row count differs or a bound fails.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "vision.hpp"
#include "vision_encoder.hpp"

namespace v = gufo::models::mimo_v26::vision;

static gufo::core::Image ReadPpm(const char* path) {
  std::ifstream in(path, std::ios::binary);
  std::string magic;
  unsigned w = 0, h = 0, maxval = 0;
  if (!(in >> magic >> w >> h >> maxval) || magic != "P6" || maxval != 255) throw std::runtime_error("bad PPM");
  in.get();
  gufo::core::Image image{w, h, std::vector<std::uint8_t>(std::size_t{w} * h * 3)};
  if (!in.read(reinterpret_cast<char*>(image.pixels.data()), static_cast<std::streamsize>(image.pixels.size())))
    throw std::runtime_error("short PPM");
  return image;
}

static std::vector<float> ReadF32(const char* path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  std::vector<float> data(static_cast<std::size_t>(in.tellg()) / sizeof(float));
  in.seekg(0);
  in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
  return data;
}

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: vision_check MMPROJ exact|close [fa] IMAGE.ppm MAX_TOKENS REF.f32 ...\n");
    return 2;
  }
  const bool exact = std::strcmp(argv[2], "exact") == 0;
  if (!exact && std::strcmp(argv[2], "close") != 0) return 2;
  int arg = 3;
  const bool fa = std::strcmp(argv[arg], "fa") == 0;
  if (fa) ++arg;
  // BACKEND=gpu: the first GPU device (HIP in run_vision_gpu_check.sh; ggml reports Strix Halo as an
  // integrated GPU); otherwise the CPU.
  // The backend registry (ggml_backend_init_by_type) is in libggml, which the CPU builds don't link, so the GPU
  // path exists only when run_vision_gpu_check.sh defines VISION_CHECK_GPU.
  const bool gpu = std::getenv("BACKEND") && std::strcmp(std::getenv("BACKEND"), "gpu") == 0;
  ggml_backend_t cpu = nullptr;
  if (gpu) {
#ifdef VISION_CHECK_GPU
    cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!cpu) cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
#endif
  } else {
    cpu = ggml_backend_cpu_init();
  }
  if (!cpu) {
    std::fprintf(stderr, "no %s backend\n", gpu ? "GPU" : "CPU");
    return 2;
  }
  if (!gpu) ggml_backend_cpu_set_n_threads(cpu, std::getenv("THREADS") ? std::atoi(std::getenv("THREADS")) : 8);
  std::printf("backend: %s\n", ggml_backend_name(cpu));
  v::Encoder encoder(argv[1], cpu, fa);
  int failed = 0;
  for (; arg + 2 < argc; arg += 3) {
    const auto image = ReadPpm(argv[arg]);
    const auto grid = v::PlanGrid(image.width, image.height, static_cast<std::uint32_t>(std::atoi(argv[arg + 1])));
    const auto resized = v::ResizeBicubic(image, grid.width, grid.height);
    const auto t0 = std::chrono::steady_clock::now();
    const auto rows = encoder.Encode(resized);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const auto ref = ReadF32(argv[arg + 2]);
    const std::size_t dim = static_cast<std::size_t>(encoder.Dim());
    std::printf("%s: %ux%u -> %ux%u, %u tokens (ours %zu, reference %zu), %.1f s\n", argv[arg], image.width,
                image.height, grid.width, grid.height, grid.Tokens(), rows.size() / dim, ref.size() / dim, secs);
    if (rows.size() != ref.size()) {
      std::printf("FAIL: row count differs\n");
      ++failed;
      continue;
    }
    double min_cos = 1.0, err2 = 0.0, ref2 = 0.0, max_abs = 0.0;
    for (std::size_t r = 0; r < rows.size() / dim; ++r) {
      double dot = 0, a2 = 0, b2 = 0;
      for (std::size_t i = 0; i < dim; ++i) {
        const double a = rows[r * dim + i], b = ref[r * dim + i];
        dot += a * b;
        a2 += a * a;
        b2 += b * b;
        err2 += (a - b) * (a - b);
        max_abs = std::max(max_abs, std::fabs(a - b));
      }
      ref2 += b2;
      min_cos = std::min(min_cos, dot / std::sqrt(a2 * b2));
    }
    const double rel = std::sqrt(err2 / ref2);
    const bool ok = exact ? rel <= 1e-6 : (min_cos >= 0.998 && rel <= 2e-2);
    std::printf("%s: min row cosine %.7f, relative L2 %.3e, max |diff| %.4g\n", ok ? "PASS" : "FAIL", min_cos, rel,
                max_abs);
    failed += ok ? 0 : 1;
  }
  ggml_backend_free(cpu);
  return failed;
}
