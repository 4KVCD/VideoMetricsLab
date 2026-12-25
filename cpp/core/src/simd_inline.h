// For the small functions of the vector code's innermost loops, which must not become calls.
#pragma once

#if defined(_MSC_VER)
#define VML_FORCE_INLINE __forceinline
#else
#define VML_FORCE_INLINE inline __attribute__((always_inline))
#endif
// The same for a lambda, after its parameters; MSVC, which only compiles these files without clang-cl, decides itself.
#if defined(_MSC_VER) && !defined(__clang__)
#define VML_FORCE_INLINE_LAMBDA
#else
#define VML_FORCE_INLINE_LAMBDA __attribute__((always_inline))
#endif
