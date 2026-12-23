// Force-included into every host C++ translation unit (CMakeLists.txt).
// HIP defines `__noinline__` as a macro, which breaks libstdc++'s [[__gnu__::__noinline__]] (GCC 16 <format>,
// reached through <chrono>). The standard headers come first, then HIP, then the macro is removed for good.
#pragma once

#include <chrono>
#include <format>
#include <functional>
#include <memory>
#include <string>
#include <thread>

#include <hip/hip_runtime.h>

#undef __noinline__
