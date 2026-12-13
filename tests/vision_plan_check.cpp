// Properties of the image grid planner and the image budget over many image
// sizes (the llama.cpp comparison of exact grids is run_vision_check.sh):
// sides are multiples of 32, an image never gets fewer than kMinImageRows
// rows or more than its cap, and CheckImageBudget refuses exactly the image
// counts that cannot fit.
// Usage: vision_plan_check   (built by run_vision_plan_check.sh)
#include <cstdio>
#include <stdexcept>

#include "vision.hpp"

namespace v = gufo::models::mimo_v26::vision;

int main() {
  int failures = 0;
  std::uint32_t min_rows = ~0u, max_rows = 0;
  long planned = 0, refused = 0;
  const auto check = [&](std::uint32_t w, std::uint32_t h, std::uint32_t cap) {
    v::Grid g;
    try {
      g = v::PlanGrid(w, h, cap);
    } catch (const std::invalid_argument&) {
      ++refused;
      return;
    }
    ++planned;
    if (g.width % v::kFactor || g.height % v::kFactor || g.Tokens() < v::kMinImageRows || g.Tokens() > cap ||
        g.width * g.height < v::kMinPixels) {
      if (++failures < 10) std::printf("FAIL %ux%u cap %u -> %ux%u (%u rows)\n", w, h, cap, g.width, g.height, g.Tokens());
    }
    min_rows = std::min(min_rows, g.Tokens());
    max_rows = std::max(max_rows, g.Tokens());
  };
  for (std::uint32_t w = 1; w <= 4096; w += (w < 128 ? 1 : 37))
    for (std::uint32_t h = 1; h <= 4096; h += (h < 128 ? 1 : 41)) {
      check(w, h, v::kMaxTokens);
      check(w, h, v::kLowDetailMaxTokens);
    }
  for (std::uint32_t side : {1u, 10000u, 65535u}) check(side, side, v::kMaxTokens);
  if (min_rows != v::kMinImageRows) {
    std::printf("FAIL: the fewest rows seen is %u, kMinImageRows is %u\n", min_rows, v::kMinImageRows);
    ++failures;
  }
  if (max_rows != v::kMaxTokens) {
    std::printf("FAIL: the most rows seen is %u, the cap is %u\n", max_rows, v::kMaxTokens);
    ++failures;
  }
  // 1x1 is enlarged to the minimum; a 1x4096 sliver is refused, not truncated.
  if (v::PlanGrid(1, 1) != v::Grid{64, 64}) ++failures;
  bool sliver_refused = false;
  try { (void)v::PlanGrid(1, 100000); } catch (const std::invalid_argument&) { sliver_refused = true; }
  if (!sliver_refused) { std::printf("FAIL: 1x100000 was planned\n"); ++failures; }
  // Budget: n images fit when text + n * kMinImageRows <= context.
  const auto fits = [](std::size_t text, std::size_t images, std::size_t context) {
    try { v::CheckImageBudget(text, images, context); return true; } catch (const std::invalid_argument&) { return false; }
  };
  if (!fits(100, 10, 140) || fits(101, 10, 140) || fits(0, 36, 140) || !fits(0, 35, 140) || fits(0, ~std::size_t{0} / 2, 140))
    { std::printf("FAIL: image budget\n"); ++failures; }
  std::printf("%s: %ld sizes planned (rows %u-%u), %ld refused as too extreme, %d failures\n",
              failures ? "FAIL" : "PASS", planned, min_rows, max_rows, refused, failures);
  return failures ? 1 : 0;
}
