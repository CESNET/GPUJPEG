Third-Party Code and Licenses
=============================

GPUJPEG contains the following third-party source code. The complete license
texts are kept verbatim in the file headers referenced below; this file only
attributes the components and points to them. The license of GPUJPEG itself is
in [COPYING](COPYING).

Components marked optional are compiled only when their build option is
enabled.

Independent JPEG Group (libjpeg-turbo)
--------------------------------------

- Files: `src/utils/jchuff.c`, `src/utils/jchuff.h`
- Copyright (C) 1991-1997, Thomas G. Lane; libjpeg-turbo modifications by
  D. R. Commander, Ken Murchison, Matthieu Darbois, Matthias Räncker,
  Arm Limited and Felix Hanau
- License: IJG; full text in `src/utils/jchuff.c`
- **This software is based in part on the work of the Independent JPEG Group.**
- Changes to the original files (required to be indicated by the IJG license):
  the file was reduced to the Huffman table generator only, the function was
  renamed from `jpeg_gen_optimal_table()` to `gj_gen_optimal_table()`, the
  table and frequency types are GPUJPEG's, the encoder object parameter was
  dropped, and `ERREXIT` was replaced by GPUJPEG's `ERROR_MSG` with a `-1`
  return value (libjpeg's error manager is not available without the encoder
  object)
- The code is used to generate optimal Huffman tables
  (encoder option `enc_huff_optimal`).
- **Optional**: can be disabled with `-DENABLE_JCHUFF=OFF` (default `ON`). When it
  is disabled, the `enc_huff_optimal` encoder option is not available.

stb_image, stb_image_write
--------------------------

- Files: `src/utils/stb_image.h` (v2.30), `src/utils/stb_image_write.h` (v1.16)
- Author: Sean Barrett, <http://nothings.org/stb>
- License: public domain (MIT alternative); full text in the file headers
- Used for BMP/TGA/PNG image input and output.

fpnge
-----

- Files: `src/utils/fpnge.h`, `src/utils/fpnge.cc`
- Copyright 2021 Google LLC
- License: Apache License 2.0, short-form notice in the file headers, full text
  at <https://www.apache.org/licenses/LICENSE-2.0>
- Unmodified upstream copy (no separate `NOTICE` file is shipped with it)
- **Optional** PNG encoder, compiled only with `-DENABLE_FPNGE=ON` (default
  `OFF`)

NVIDIA Corporation
------------------

- Files: `src/gpujpeg_dct_gpu.cu`
- Copyright 1993-2010 NVIDIA Corporation
- The header refers to the NVIDIA end user license agreement (EULA) of the CUDA
  GPU Computing SDK from which the GPU DCT/IDCT code is derived. That agreement
  allows derivative works to be redistributed provided NVIDIA's copyright
  notices are retained and the accompanying documentation states "This software
  contains source code provided by NVIDIA Corporation." (see
  [README.md](README.md)); redistributing the unmodified SDK samples on their
  own and implying NVIDIA endorsement are not permitted. Newer NVIDIA sample
  code is published under BSD 3-Clause instead.
- Not optional: the GPU DCT/IDCT kernels are needed by both the encoder and the
  decoder.

getopt_long
-----------

- Files: `src/utils/getopt.c`, `src/utils/getopt.h`
- Copyright (c) 2002 Todd C. Miller <millert@openbsd.org> and
  Copyright (c) 2000 The NetBSD Foundation, Inc. (code contributed by Dieter
  Baron and Thomas Klausner)
- License: OpenBSD/NetBSD permission notices; full text in the file headers
- Unmodified upstream copy
- Compiled only on platforms that do not provide `getopt_long` themselves.
