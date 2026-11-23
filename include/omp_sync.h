#pragma once

// Synchronization helpers built on the OpenMP runtime.

#include <omp.h>
#include <sched.h>

// ---------------------------------------------------------------------------
// ThreadSanitizer hooks
// ---------------------------------------------------------------------------

// ThreadSanitizer cannot see inside the OpenMP runtime, so it does not know
// the ordering that OpenMP locks and team fork/join provide. These hooks
// describe that ordering to it and compile to nothing in normal builds.
#if defined(__SANITIZE_THREAD__)
#define GOMOKU_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GOMOKU_TSAN 1
#endif
#endif

#ifdef GOMOKU_TSAN
extern "C" {
void __tsan_acquire(void* address);
void __tsan_release(void* address);
}

inline void TsanAcquire(void* address) { __tsan_acquire(address); }
inline void TsanRelease(void* address) { __tsan_release(address); }
#else
inline void TsanAcquire(void*) {}
inline void TsanRelease(void*) {}
#endif

// Marks where an OpenMP team forks and joins for ThreadSanitizer.
class TeamSync {
 public:
  // Called by the forking thread just before and just after the region.
  void Fork() { TsanRelease(&fork_); }
  void Join() { TsanAcquire(&join_); }

  // Called by every team thread as it enters and leaves the region.
  void Enter() { TsanAcquire(&fork_); }
  void Leave() { TsanRelease(&join_); }

 private:
  char fork_ = 0;
  char join_ = 0;
};

// ---------------------------------------------------------------------------
// Locks and waiting
// ---------------------------------------------------------------------------

// Owns an OpenMP lock created with `Hint`. A copy gets its own unlocked lock,
// so objects holding one stay copyable and movable.
template <omp_sync_hint_t Hint>
class HintedOmpLock {
 public:
  HintedOmpLock() { omp_init_lock_with_hint(&lock_, Hint); }
  HintedOmpLock(const HintedOmpLock&) { omp_init_lock_with_hint(&lock_, Hint); }
  HintedOmpLock& operator=(const HintedOmpLock&) { return *this; }
  ~HintedOmpLock() { omp_destroy_lock(&lock_); }

  void Acquire() {
    omp_set_lock(&lock_);
    TsanAcquire(&lock_);
  }

  void Release() {
    TsanRelease(&lock_);
    omp_unset_lock(&lock_);
  }

 private:
  omp_lock_t lock_;
};

// General-purpose lock.
using OmpLock = HintedOmpLock<omp_sync_hint_none>;

// Lock for objects that are created in bulk and rarely contended, such as
// tree nodes. The hint lets the runtime pick a lock that is cheap to create.
using OmpNodeLock = HintedOmpLock<omp_sync_hint_uncontended>;

// Holds a lock for the lifetime of the guard.
template <typename Lock>
class OmpLockGuard {
 public:
  explicit OmpLockGuard(Lock& lock) : lock_(lock) { lock_.Acquire(); }
  OmpLockGuard(const OmpLockGuard&) = delete;
  OmpLockGuard& operator=(const OmpLockGuard&) = delete;
  ~OmpLockGuard() { lock_.Release(); }

 private:
  Lock& lock_;
};

// Backoff for polling loops. OpenMP has no condition variables, so a thread
// waiting for another one polls: it spins briefly, then yields its time slice.
class SpinWait {
 public:
  void Pause() {
    if (spins_ < kSpinsBeforeYield) {
      ++spins_;
      CpuRelax();
    } else {
      sched_yield();
    }
  }

 private:
  static constexpr int kSpinsBeforeYield = 128;

  static void CpuRelax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
  }

  int spins_ = 0;
};
