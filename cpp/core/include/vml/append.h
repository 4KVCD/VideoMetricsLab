// Range-append helper.
#pragma once

#include <iterator>

namespace vml {

// Appends all elements of `from` to the end of `to`.
template <class Items, class Range>
void append(Items& to, const Range& from) {
    to.insert(to.end(), std::begin(from), std::end(from));
}

}  // namespace vml
