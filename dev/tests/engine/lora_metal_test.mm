// Original F32 factors over BF16 input: F32 rank intermediate, BF16 delta,
// then BF16 addition to unchanged base output. Exercises odd matrix/rank
// tails, strided fused columns, guard rows and exact buffer extents.
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/LoRA.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <vector>

using namespace splash;
using test::require;
using test::floatToBf16;
using test::bf16ToFloat;

namespace {
metal::MetalBuffer buffer(metal::MetalBackend &backend, const void *data, uint64_t bytes) {
  auto result = test::sharedBuffer(backend, bytes);
  std::memcpy(result.contents(), data, bytes);
  return result;
}

// Each lane's F32 products and additions, followed by at most 31 SIMD
// additions, are bounded by gamma_(2*n+32) * sum(abs(products)). This is
// conservative for FMA and any SIMD reduction tree; fixtures are normal F32.
double dotError(uint32_t size, double magnitude) {
  const double operations = 2.0 * size + 32.0;
  const double unit = std::ldexp(1.0, -24);
  return operations * unit / (1.0 - operations * unit) * magnitude;
}

// This exact dyadic delta lies just above half a base-output ULP. Rounding
// the delta to BF16 first makes a tie that rounds to 0.5; collapsing the two
// casts would instead return the next BF16 value. No reduction error exists.
void checkRoundingBoundary(metal::MetalBackend &backend) {
  const uint16_t input = floatToBf16(1.0F), base = floatToBf16(0.5F);
  const float down = 1.0F, up = 0x1p-10F + 0x1p-21F;
  auto update = std::make_shared<ops::LowRankUpdate>();
  update->parts.push_back({buffer(backend, &down, 4), buffer(backend, &up, 4), 1, 1, 0, 1, 2.0F});
  ops::Projection projection(1, 1, ops::BlockWeights{{ops::QuantizedSegment::floats(1, 1, {})}});
  projection.lowRank = update;
  const auto x = buffer(backend, &input, 2), y = buffer(backend, &base, 2);
  const auto scratch = test::sharedBuffer(backend, 4);
  metal::CommandGraph graph;
  ops::addLowRank(graph, x, y, scratch, projection, 1);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  require(floatToBf16(0.5F + up * 2.0F) != base, "LoRA rounding fixture failed to distinguish cast contraction");
  require(*static_cast<const uint16_t *>(y.contents()) == base,
          "LoRA must round the BF16 delta before adding the BF16 base output");
}

void check(metal::MetalBackend &backend, uint32_t rows, uint32_t rank, bool exact) {
  constexpr uint32_t input = 67, columns = 137, adapted = 53, offset = 3, stride = 2;
  std::vector<uint16_t> x(uint64_t{rows} * input), base(uint64_t{rows + 2} * columns);
  std::vector<float> down(uint64_t{rank} * input), up(uint64_t{adapted} * rank);
  for (size_t at = 0; at < x.size(); ++at)
    x[at] = floatToBf16(float(int(at % 13) - 6) * 0.125F);
  for (size_t at = 0; at < base.size(); ++at)
    base[at] = floatToBf16(float(int(at % 7) - 3) * 0.125F);
  for (size_t at = 0; at < down.size(); ++at)
    down[at] = float(int(at % 17) - 8) * 0.0009765625F +
               (exact ? 0.0F : float(at % 3) * 0.0000002384185791015625F);
  for (size_t at = 0; at < up.size(); ++at)
    up[at] = float(int(at % 11) - 5) * 0.00390625F +
             (exact ? 0.0F : float(at % 5) * 0.00000095367431640625F);
  auto update = std::make_shared<ops::LowRankUpdate>();
  update->parts.push_back({buffer(backend, down.data(), down.size() * 4),
                           buffer(backend, up.data(), up.size() * 4), rank, adapted, offset, stride, 2.0F});
  ops::Projection projection(columns, input, ops::BlockWeights{{ops::QuantizedSegment::floats(columns, input, {})}});
  projection.lowRank = update;
  const auto xb = buffer(backend, x.data(), x.size() * 2);
  const auto yb = buffer(backend, base.data(), base.size() * 2);
  std::vector<float> scratch(uint64_t{rows} * rank + 16, 123.0F);
  const auto rb = buffer(backend, scratch.data(), scratch.size() * 4);
  metal::CommandGraph graph;
  ops::addLowRank(graph, xb, yb, rb, projection, rows);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *result = static_cast<const uint16_t *>(yb.contents());
  const auto *intermediate = static_cast<const float *>(rb.contents());
  std::vector<float> expected(uint64_t{rows} * rank);
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t r = 0; r < rank; ++r) {
      double sum = 0, magnitude = 0;
      for (uint32_t k = 0; k < input; ++k) {
        const double product = double(bf16ToFloat(x[uint64_t{row} * input + k])) * down[uint64_t{r} * input + k];
        sum += product;
        magnitude += std::abs(product);
      }
      expected[uint64_t{row} * rank + r] = static_cast<float>(sum);
      // The exact fixture uses integral dyadics whose product/sum integer
      // numerators have fewer than 24 bits, independent of reduction order.
      require(exact ? intermediate[uint64_t{row} * rank + r] == sum
                    : std::abs(intermediate[uint64_t{row} * rank + r] - sum) <= dotError(input, magnitude),
              "LoRA down exceeds the F32 dot forward-error bound");
    }
  for (uint32_t row = 0; row < rows + 2; ++row)
    for (uint32_t column = 0; column < columns; ++column) {
      const size_t at = uint64_t{row} * columns + column;
      uint16_t wanted = base[at], delta = 0;
      double deltaProduct = 0, actualIntermediateProduct = 0, error = 0;
      float lower = bf16ToFloat(wanted), upper = lower;
      if (row < rows && column >= offset && (column - offset) % stride == 0 &&
          (column - offset) / stride < adapted) {
        double sum = 0;
        const uint32_t out = (column - offset) / stride;
        for (uint32_t r = 0; r < rank; ++r)
          sum += double(expected[uint64_t{row} * rank + r]) * up[uint64_t{out} * rank + r];
        deltaProduct = sum * 2.0;
        double magnitude = 0;
        for (uint32_t r = 0; r < rank; ++r) {
          const double product = double(intermediate[uint64_t{row} * rank + r]) * up[uint64_t{out} * rank + r];
          actualIntermediateProduct += product;
          magnitude += std::abs(product);
        }
        delta = floatToBf16(static_cast<float>(sum) * 2.0F);
        wanted = floatToBf16(bf16ToFloat(base[at]) + bf16ToFloat(delta));
        error = dotError(rank, magnitude) * 2.0;
        const auto roundOutput = [&](double value) {
          const uint16_t roundedDelta = floatToBf16(static_cast<float>(value));
          return bf16ToFloat(floatToBf16(bf16ToFloat(base[at]) + bf16ToFloat(roundedDelta)));
        };
        lower = roundOutput(actualIntermediateProduct * 2.0 - error);
        upper = roundOutput(actualIntermediateProduct * 2.0 + error);
      }
      const bool adaptedColumn = row < rows && column >= offset && (column - offset) % stride == 0 &&
                                 (column - offset) / stride < adapted;
      // An ill-conditioned F32 dot may straddle a BF16 midpoint. Permit only
      // outputs obtained by the specified two BF16 roundings within its
      // derived F32 interval. Untouched columns and exact fixtures stay exact.
      if ((exact || !adaptedColumn) ? result[at] != wanted
                                   : !(bf16ToFloat(result[at]) >= lower && bf16ToFloat(result[at]) <= upper)) {
        std::ostringstream detail;
        detail << std::setprecision(17)
               << "LoRA BF16 mismatch exact=" << exact << " rows=" << rows << " rank=" << rank
               << " row=" << row << " column=" << column
               << " expected_bits=0x" << std::hex << wanted
               << " actual_bits=0x" << result[at] << " base_bits=0x" << base[at]
               << " delta_bits=0x" << delta << std::dec
               << " reference_delta=" << deltaProduct
               << " actual_mid_delta=" << actualIntermediateProduct * 2.0
               << " f32_error_bound=" << error << " permitted_output=[" << lower << ',' << upper << ']'
               << " first_mid=" << intermediate[uint64_t{std::min(row, rows - 1)} * rank]
               << " expected=" << bf16ToFloat(wanted) << " actual=" << bf16ToFloat(result[at]);
        throw std::runtime_error(detail.str());
      }
    }
  for (size_t at = expected.size(); at < scratch.size(); ++at)
    require(intermediate[at] == 123.0F, "LoRA wrote past the rank scratch rows");
  test::requireExtent(backend, rb, uint64_t{rows} * rank * 4, 4, "LoRA rank scratch",
      [&](metal::CommandGraph &checked, const metal::MetalBuffer &rankBuffer) {
        ops::addLowRank(checked, xb, yb, rankBuffer, projection, rows);
      });
}
}

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  try {
    metal::MetalBackend backend(argv[1]);
    checkRoundingBoundary(backend);
    for (const uint32_t rows : {1, 7, 16, 65, 129})
      for (const uint32_t rank : {1, 3, 64, 255, 256})
        for (const bool exact : {true, false}) check(backend, rows, rank, exact);
    std::cout << "factorized_lora=PASS F32_factors F32_rank BF16_delta strided_columns guarded_rows\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "factorized_lora=FAIL " << error.what() << '\n';
    return 1;
  }
}
