// Range-append helper.
#pragma once

#include <iterator>
#include <vector>

namespace vml {

// Appends all elements of `from` to the end of `to`.
template <class Items, class Range>
void append(Items& to, const Range& from) {
    to.insert(to.end(), std::begin(from), std::end(from));
}

// Only an owning vector can give up its elements. A temporary view can still borrow live data.
template <class T>
void append(std::vector<T>& to, std::vector<T>&& from) {
    if (to.capacity() == 0) to.swap(from);
    else to.insert(to.end(), std::make_move_iterator(from.begin()), std::make_move_iterator(from.end()));
}

}  // namespace vml
