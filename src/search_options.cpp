#include "search_options.h"

#include <cassert>
#include <cmath>
#include <string>
#include <vector>

namespace {

// Validation rule pairing a predicate, error message, and default resetter.
struct OptionRule {
  bool (*holds)(const SearchOptions&);
  const char* message;
  void (*reset)(SearchOptions&);
};

template <auto Field>
void ResetField(SearchOptions& options) {
  options.*Field = SearchOptions{}.*Field;
}

const OptionRule kOptionRules[] = {
    {
        [](const SearchOptions& o) { return o.playouts > 0; },
        "playouts must be > 0",
        ResetField<&SearchOptions::playouts>,
    },
    {
        [](const SearchOptions& o) { return o.think_time_ms > 0; },
        "think_time_ms must be > 0",
        ResetField<&SearchOptions::think_time_ms>,
    },
    {
        [](const SearchOptions& o) {
          return std::isfinite(o.c_puct) && o.c_puct > 0.0f;
        },
        "c_puct must be > 0",
        ResetField<&SearchOptions::c_puct>,
    },
    {
        [](const SearchOptions& o) {
          return std::isfinite(o.temperature) && o.temperature >= 0.0f;
        },
        "temperature must be >= 0",
        ResetField<&SearchOptions::temperature>,
    },
    {
        [](const SearchOptions& o) {
          return o.num_sampling_moves >= 0 &&
                 o.num_sampling_moves <= kActionCount;
        },
        "num_sampling_moves must be in 0..225",
        ResetField<&SearchOptions::num_sampling_moves>,
    },
    {
        [](const SearchOptions& o) {
          return std::isfinite(o.virtual_loss) && o.virtual_loss > 0.0f;
        },
        "virtual_loss must be > 0",
        ResetField<&SearchOptions::virtual_loss>,
    },
    {
        [](const SearchOptions& o) {
          return o.threads > 0 && o.threads <= SearchOptions::kMaxThreads;
        },
        "threads must be in 1..64",
        ResetField<&SearchOptions::threads>,
    },
    {
        [](const SearchOptions& o) { return o.batch_timeout_us > 0; },
        "batch_timeout_us must be > 0",
        ResetField<&SearchOptions::batch_timeout_us>,
    },
    {
        [](const SearchOptions& o) {
          return o.batch_size > 0 && o.batch_size <= o.threads;
        },
        "batch_size must be in 1..threads",
        ResetField<&SearchOptions::batch_size>,
    },
};

static_assert(kActionCount == 225 && SearchOptions::kMaxThreads == 64,
              "Update the option rule messages");

}  // namespace

std::vector<std::string> SearchOptions::Validate() const {
  std::vector<std::string> violations;
  for (const OptionRule& rule : kOptionRules) {
    if (!rule.holds(*this)) violations.emplace_back(rule.message);
  }
  return violations;
}

SearchOptions SearchOptions::Sanitized() const {
  SearchOptions options = *this;
  for (const OptionRule& rule : kOptionRules) {
    if (!rule.holds(options)) rule.reset(options);
  }
  assert(options.IsValid());
  return options;
}
