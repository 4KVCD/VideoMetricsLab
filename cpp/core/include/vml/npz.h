// Minimal NumPy `.npy` / `.npz` reader and writer for metric_cache.h
// (supports 1D/scalar little-endian ints/floats and `<U` Unicode scalars).
#pragma once

#include <cstddef>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vml {

// In-memory representation of a NumPy array (`descr` e.g. "<i4", "<f8", "<U400",
// empty `shape` for scalars, C-order raw `data`).
struct NpyArray {
    std::string descr;
    std::vector<std::size_t> shape;
    std::string data;
};

// Constructors for the array types stored in cached score `.npz` files.
NpyArray npy_int32(const std::vector<int>& values);
NpyArray npy_float64(const std::vector<double>& values);
NpyArray npy_float32(const std::vector<float>& values);
NpyArray npy_float64_scalar(double value);
NpyArray npy_text(std::string_view utf8);

// Converts any numeric `.npy` array to doubles, or std::nullopt for non-numeric types.
std::optional<std::vector<double>> npy_numbers(const NpyArray& array);

// Decodes a `<U` Unicode scalar to UTF-8 (trimming trailing NULs), or std::nullopt.
std::optional<std::string> npy_text_value(const NpyArray& array);

// Validate every array, returning only the named members (all if keep is empty).
// Even unrequested arrays must pass ZIP integrity and NPY shape checks.
std::optional<std::map<std::string, NpyArray>> read_npz(
    const std::filesystem::path& path, std::initializer_list<std::string_view> keep = {});

// Serializes `arrays` into a deflated `.npz` zip archive (compatible with
// `np.savez_compressed`). Throws std::runtime_error on compression failure.
std::string npz_bytes(const std::vector<std::pair<std::string, NpyArray>>& arrays);

}  // namespace vml
