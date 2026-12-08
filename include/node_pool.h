#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <vector>

// Block-based monotonic arena allocator for MCTS tree nodes.
// Allocates contiguous chunks of default-constructed `Node` arrays without
// invalidating earlier pointers. `Reset()` rewinds the cursor to reuse
// already-allocated blocks across searches. Cache-line aligned so per-thread
// pool instances stored in a vector do not false-share their cursor fields.
template <typename Node>
class alignas(64) NodePool {
 public:
  static constexpr std::size_t kDefaultBlockSize = 4096;

  explicit NodePool(std::size_t block_size = kDefaultBlockSize)
      : block_size_(block_size) {}

  NodePool(const NodePool&) = delete;
  NodePool& operator=(const NodePool&) = delete;
  NodePool(NodePool&&) noexcept = default;
  NodePool& operator=(NodePool&&) noexcept = default;

  // Returns a contiguous array of `count` nodes from the current or next block.
  Node* AllocateArray(std::size_t count) {
    if (count == 0) return nullptr;

    while (block_index_ < blocks_.size() &&
           used_ + count > blocks_[block_index_].capacity) {
      ++block_index_;
      used_ = 0;
    }

    if (block_index_ == blocks_.size()) {
      const std::size_t capacity = std::max(block_size_, count);
      blocks_.push_back({std::make_unique<Node[]>(capacity), capacity});
      used_ = 0;
    }

    Node* ptr = blocks_[block_index_].data.get() + used_;
    used_ += count;
    return ptr;
  }

  // Rewinds the allocation cursor so subsequent searches reuse existing blocks.
  void Reset() {
    block_index_ = 0;
    used_ = 0;
  }

 private:
  struct Block {
    std::unique_ptr<Node[]> data;
    std::size_t capacity = 0;
  };

  std::size_t block_size_;
  std::vector<Block> blocks_;
  std::size_t block_index_ = 0;
  std::size_t used_ = 0;
};
