/**
 * @file
 * Copyright (c) 2026, CESNET z.s.p.o
 *
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#ifndef GPUJPEG_OPTIMAL_HUFFMAN_TAB_GEN_GPU_H
#define GPUJPEG_OPTIMAL_HUFFMAN_TAB_GEN_GPU_H

struct gpujpeg_encoder;

#ifdef __cplusplus
extern "C" {
#endif

struct gpujpeg_huffman_optimal_tab_gen *
gpujpeg_huffman_optimal_tab_gpu_create();

void
gpujpeg_huffman_optimal_tab_gpu_destroy(struct gpujpeg_huffman_optimal_tab_gen* huffman_optimized);


/// @retval 0 if succeeded
/// @retval non-zero otherwise
int
gpujpeg_huffman_optimal_tab_gpu_generate(
    struct gpujpeg_encoder* encoder, struct gpujpeg_huffman_optimal_tab_gen* huffman_optimized);

#ifdef __cplusplus
}
#endif

#endif // GPUJPEG_OPTIMAL_HUFFMAN_TAB_GEN_GPU_H
