#include "search_options.h"

#include <cassert>
#include <cmath>

namespace {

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
        [](const SearchOptions& o) {
          return std::isfinite(o.c_uct) && o.c_uct > 0.0f;
        },
        "c_uct must be > 0",
        ResetField<&SearchOptions::c_uct>,
    },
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
};

static_assert(SearchOptions::kMaxThreads == 64,
              "Update threads validation error message");

}  // namespace

std::vector<std::string> SearchOptions::Validate() const {
  std::vector<std::string> errors;
  for (const OptionRule& rule : kOptionRules) {
    if (!rule.holds(*this)) errors.emplace_back(rule.message);
  }
  return errors;
}

SearchOptions SearchOptions::Sanitized() const {
  SearchOptions options = *this;
  for (const OptionRule& rule : kOptionRules) {
    if (!rule.holds(options)) rule.reset(options);
  }
  assert(options.IsValid());
  return options;
}
