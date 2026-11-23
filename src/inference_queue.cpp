#include "inference_queue.h"

#include <algorithm>
#include <cassert>

struct InferenceQueue::Request {
  GamePosition position;
  Evaluation result;
  Clock::time_point enqueued;

  // Set under the queue lock and polled atomically by the waiting client.
  int done = 0;
};

// ---------------------------------------------------------------------------
// Lifecycle and client requests
// ---------------------------------------------------------------------------

InferenceQueue::InferenceQueue(PolicyValueEvaluator& evaluator, int batch_size,
                               std::chrono::microseconds timeout)
    : evaluator_(evaluator),
      batch_size_(static_cast<size_t>(batch_size)),
      timeout_(timeout) {}

InferenceQueue::~InferenceQueue() { assert(clients_ == 0 && pending_.empty()); }

InferenceQueue::Client InferenceQueue::Connect() {
  OmpLockGuard guard(lock_);
  ++clients_;
  return Client(this);
}

InferenceQueue::Stats InferenceQueue::stats() const {
  OmpLockGuard guard(lock_);
  return stats_;
}

Evaluation InferenceQueue::Evaluate(const GamePosition& position) {
  Request request{position, {}, Clock::now()};
  {
    OmpLockGuard guard(lock_);
    if (error_) std::rethrow_exception(error_);

    pending_.push_back(&request);
#pragma omp atomic update
    ++events_;
  }

  // Poll until the batch evaluator has published this request's result.
  SpinWait wait;
  while (true) {
    int done;
#pragma omp atomic read
    done = request.done;
    if (done) break;
    wait.Pause();
  }

  // The evaluator sets `done` while holding the lock, so taking the lock here
  // waits until it has stopped touching the request.
  OmpLockGuard guard(lock_);
  if (error_) std::rethrow_exception(error_);
  return request.result;
}

void InferenceQueue::Disconnect() {
  OmpLockGuard guard(lock_);
  --clients_;
#pragma omp atomic update
  ++events_;
}

// ---------------------------------------------------------------------------
// Batch evaluation loop
// ---------------------------------------------------------------------------

bool InferenceQueue::IsBatchReady() const {
  return pending_.size() >= batch_size_ ||
         static_cast<int>(pending_.size()) >= clients_;
}

void InferenceQueue::Run() {
  std::vector<Request*> batch;
  while (WaitForBatch(batch)) EvaluateBatch(batch);
}

// Fills `batch` with up to `batch_size_` requests once a batch is ready or the
// oldest request has timed out. Returns false when all clients have left.
bool InferenceQueue::WaitForBatch(std::vector<Request*>& batch) {
  batch.clear();

  SpinWait wait;
  std::int64_t seen_events = -1;
  Clock::time_point deadline = Clock::time_point::max();

  while (true) {
    std::int64_t events;
#pragma omp atomic read
    events = events_;

    // Take the lock only when the queue changed or the timeout expired.
    if (events != seen_events || Clock::now() >= deadline) {
      seen_events = events;

      OmpLockGuard guard(lock_);
      if (pending_.empty()) {
        if (clients_ == 0) return false;
        deadline = Clock::time_point::max();
      } else {
        deadline = pending_.front()->enqueued + timeout_;
        if (IsBatchReady() || Clock::now() >= deadline) {
          const size_t count = std::min(batch_size_, pending_.size());
          batch.assign(pending_.begin(), pending_.begin() + count);
          pending_.erase(pending_.begin(), pending_.begin() + count);
          return true;
        }
      }
    }

    wait.Pause();
  }
}

// Runs one model call for `batch` and publishes the results to its clients.
void InferenceQueue::EvaluateBatch(const std::vector<Request*>& batch) {
  // Run model inference without holding the queue lock. The requests stay
  // valid and unchanged because their clients are blocked until `done` is set.
  std::vector<Evaluation> results;
  std::exception_ptr error;
  Clock::duration elapsed{};
  try {
    std::vector<GamePosition> positions;
    positions.reserve(batch.size());
    for (const Request* request : batch) {
      positions.push_back(request->position);
    }

    const auto start = Clock::now();
    results = evaluator_.EvaluateBatch(positions);
    elapsed = Clock::now() - start;
    assert(results.size() == positions.size());
  } catch (...) {
    error = std::current_exception();
  }

  // Update statistics and release waiting clients.
  OmpLockGuard guard(lock_);
  stats_.inference_ms +=
      std::chrono::duration<double, std::milli>(elapsed).count();
  ++stats_.batches;
  stats_.batched_positions += static_cast<std::int64_t>(batch.size());

  if (error && !error_) error_ = error;

  const auto complete = [](Request* request) {
#pragma omp atomic write
    request->done = 1;
  };

  for (size_t i = 0; i < batch.size(); ++i) {
    if (!error) batch[i]->result = results[i];
    complete(batch[i]);
  }

  if (error_) {
    for (Request* request : pending_) complete(request);
    pending_.clear();
  }
}
