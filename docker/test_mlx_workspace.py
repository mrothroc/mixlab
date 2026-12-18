"""Compile the pinned CUDA workspace helper with a non-allocating byte recorder."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

from test_mlx_allocator import method

HEADER = r"""
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#define NDEBUG
using std::size_t;

namespace cuda {
// Only the unpatched helper uses this.
size_t ceil_div(size_t bytes, size_t unit) { return (bytes + unit - 1) / unit; }
}
constexpr int int8 = 1;
struct array {
  void* ptr;
  size_t bytes = 1;
  array(void* p, std::initializer_list<int> shape, int dtype) : ptr(p) {
    for (int extent : shape) bytes *= extent;
    bytes *= dtype;
  }
};
template <typename T> T* gpu_ptr(const array& a) { return static_cast<T*>(a.ptr); }
namespace cu {
struct CommandEncoder {
  size_t allocated = 0, retained = 0;
  void add_temporary(const array& a) { retained = a.bytes; }
};
void* malloc_async(size_t size, CommandEncoder& e) {
  e.allocated = size;
  return &e;
}
}
"""

CHECKS = r"""
int main(int argc, char**) {
  constexpr size_t gib = size_t{1} << 30;
  constexpr size_t largest = size_t{std::numeric_limits<int>::max()} * 256;
  constexpr size_t reported = 3457470480;
  if (argc > 1) {
    cu::CommandEncoder e;
    allocate_workspace(e, reported);
    // The old 32-bit temporary sign-extends the rounded allocation.
    return e.allocated == size_t{3457470720} - 4 * gib ? 0 : 1;
  }
  for (size_t n : {size_t{0}, size_t{1}, size_t{255}, size_t{256}, size_t{257},
                   2*gib-256, 2*gib-1, 2*gib, reported, 4*gib, 4*gib+1, largest}) {
    cu::CommandEncoder e;
    auto* p = allocate_workspace(e, n);
    const size_t expected = (n + 255) & ~size_t{255};
    if (p != (n ? &e : nullptr) || e.allocated != expected || e.retained != expected)
      return 2;
  }
  for (size_t n : {largest + 1, std::numeric_limits<size_t>::max()}) {
    cu::CommandEncoder e;
    try {
      allocate_workspace(e, n);
      return 3;
    } catch (const std::overflow_error&) {
      if (e.allocated || e.retained) return 4;
    }
  }
}
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--expect-broken", action="store_true")
    args = parser.parse_args()
    body = method(args.source.read_text(), "void* allocate_workspace(")
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = Path(tmp) / "workspace.cpp", Path(tmp) / "probe"
        src.write_text(HEADER + body + CHECKS)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", str(src), "-o", str(exe)], check=True)
        subprocess.run([str(exe)] + (["broken"] if args.expect_broken else []), check=True)
    print("workspace narrowing reproduced" if args.expect_broken else "workspace boundaries passed")


if __name__ == "__main__":
    main()
