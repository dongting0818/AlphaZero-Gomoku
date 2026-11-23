#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <exception>
#include <vector>

#include "game_position.h"
#include "omp_sync.h"
#include "policy_value_network.h"

// Collects evaluation requests from worker threads into batched evaluator
// calls. The queue starts no thread of its own: one thread of an OpenMP team
// calls Run() while the other threads submit positions through their clients.
class InferenceQueue {
 public:
  class Client;

  // Accumulated batch evaluation metrics.
  struct Stats {
    double inference_ms = 0.0;
    std::int64_t batches = 0;
    std::int64_t batched_positions = 0;
  };

  InferenceQueue(PolicyValueEvaluator& evaluator, int batch_size,
                 std::chrono::microseconds timeout);
  InferenceQueue(const InferenceQueue&) = delete;
  InferenceQueue& operator=(const InferenceQueue&) = delete;
  ~InferenceQueue();

  // Registers a worker client with the queue. Connect every client before
  // Run() starts.
  Client Connect();

  // Evaluates batches on the calling thread until every client has
  // disconnected.
  void Run();

  Stats stats() const;

 private:
  using Clock = std::chrono::steady_clock;

  struct Request;

  Evaluation Evaluate(const GamePosition& position);
  void Disconnect();

  bool WaitForBatch(std::vector<Request*>& batch);
  void EvaluateBatch(const std::vector<Request*>& batch);
  bool IsBatchReady() const;

  PolicyValueEvaluator& evaluator_;
  const size_t batch_size_;
  const std::chrono::microseconds timeout_;

  // Guards the fields below.
  mutable OmpLock lock_;
  std::deque<Request*> pending_;
  int clients_ = 0;
  std::exception_ptr error_;
  Stats stats_;

  // Counts queued requests and disconnects. Updated under `lock_` and read
  // atomically by Run() to notice changes without taking the lock.
  std::int64_t events_ = 0;
};

// Worker handle for submitting positions to an InferenceQueue.
class InferenceQueue::Client {
 public:
  Client(Client&& other) noexcept : queue_(other.queue_) {
    other.queue_ = nullptr;
  }

  Client& operator=(Client&&) = delete;

  ~Client() {
    if (queue_) queue_->Disconnect();
  }

  // Submits `position` for batched evaluation and returns its result.
  Evaluation Evaluate(const GamePosition& position) {
    return queue_->Evaluate(position);
  }

 private:
  friend class InferenceQueue;

  explicit Client(InferenceQueue* queue) : queue_(queue) {}

  InferenceQueue* queue_;
};
