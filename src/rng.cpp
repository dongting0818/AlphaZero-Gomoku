#include "rng.h"

#include <cassert>

namespace {

constexpr std::uint64_t kDefaultSeed = 0x9e3779b97f4a7c15ULL;

}  // namespace

Rng::Rng(std::uint64_t seed) : state_(seed != 0 ? seed : kDefaultSeed) {}

std::uint64_t Rng::NextU64() {
  std::uint64_t z = (state_ += kDefaultSeed);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;

  return z ^ (z >> 31);
}

int Rng::NextIndex(int bound) {
  assert(bound > 0);

  // Lemire's fast range reduction: maps 32-bit uniform output into [0, bound).
  const std::uint64_t random32 = NextU64() >> 32;
  return static_cast<int>((random32 * static_cast<std::uint64_t>(bound)) >> 32);
}
