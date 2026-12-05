#pragma once

#include <omp.h>

#if defined(__SANITIZE_THREAD__)
#define GOMOKU_TSAN_ENABLED 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GOMOKU_TSAN_ENABLED 1
#endif
#endif

#ifdef GOMOKU_TSAN_ENABLED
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

// Marks where an OpenMP parallel team forks and joins for ThreadSanitizer.
class TeamSync {
 public:
  void Fork() { TsanRelease(&fork_); }
  void Join() { TsanAcquire(&join_); }
  void Enter() { TsanAcquire(&fork_); }
  void Leave() { TsanRelease(&join_); }

 private:
  char fork_ = 0;
  char join_ = 0;
};

// RAII wrapper for an OpenMP node lock with TSan annotations.
class OmpNodeLock {
 public:
  OmpNodeLock() {
#ifdef GOMOKU_OMP_LOCK_HINTS
    omp_init_lock_with_hint(&lock_, omp_sync_hint_uncontended);
#else
    omp_init_lock(&lock_);
#endif
  }

  ~OmpNodeLock() { omp_destroy_lock(&lock_); }

  OmpNodeLock(const OmpNodeLock&) = delete;
  OmpNodeLock& operator=(const OmpNodeLock&) = delete;

  void Lock() {
    omp_set_lock(&lock_);
    TsanAcquire(&lock_);
  }

  void Unlock() {
    TsanRelease(&lock_);
    omp_unset_lock(&lock_);
  }

 private:
  omp_lock_t lock_{};
};

class OmpLockGuard {
 public:
  explicit OmpLockGuard(OmpNodeLock& lock) : lock_(lock) { lock_.Lock(); }
  ~OmpLockGuard() { lock_.Unlock(); }

  OmpLockGuard(const OmpLockGuard&) = delete;
  OmpLockGuard& operator=(const OmpLockGuard&) = delete;

 private:
  OmpNodeLock& lock_;
};
