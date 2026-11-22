/** Platform-agnostic CBLAS include (see setup.py _blas_backend). */

#pragma once

#ifdef HAS_CBLAS
#  ifdef __APPLE__
#    include <Accelerate/Accelerate.h>
#  elif defined(BLAS_MKL)
#    include <mkl_cblas.h>
#  else
#    include <cblas.h>
#  endif
#endif
