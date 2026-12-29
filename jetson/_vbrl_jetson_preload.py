import ctypes
import sys
from pathlib import Path

LIBRARIES = (
  "nvpl/lib/libnvpl_blas_lp64_gomp.so.*",
  "nvpl/lib/libnvpl_lapack_lp64_gomp.so.*",
  "nvidia/*/lib/libcudss.so.*",
  "nvidia/*/lib/libcudnn.so.*",
)

for pattern in LIBRARIES:
  try:
    library = sorted(Path(__file__).parent.glob(pattern))[0]
    ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
  except (IndexError, OSError) as error:
    print(f"Could not preload {pattern}: {error}", file=sys.stderr)
