// include/basalt/platform/hip.hpp - HIP's runtime header, for host C++ translation units.
//
// Force-included into every host C++ translation unit (CMakeLists.txt): they call the HIP runtime directly.  HIP
// defines `__noinline__` (an empty macro for a non-HIP host compiler), which breaks libstdc++'s
// `[[__gnu__::__noinline__]]` in GCC 16's <format>; the macro is removed again here, before any standard header is read.
#pragma once

#include <hip/hip_runtime.h>

#ifdef __noinline__
#undef __noinline__
#endif
