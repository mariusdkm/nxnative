// The BC transcoder of nvn_bctc.h on the GPU: kernel bctc of dm/gfx/msl/bctc.metal, one thread per block. See dm/gfx/tex/README.md, "BC textures".
#pragma once
#include <stddef.h>
#include <stdint.h>
#import <Metal/Metal.h>

int nvn_bctc_gpu_init(id<MTLDevice> dev);   // 0 when the kernel's pipeline is ready
// Encodes the transcoding of nbx × nby × nbz blocks of kind (nvn_bctc_kind) from src (rows src_row, images src_img bytes apart) into dst; params: a 64-byte parameter block at
// params_off of a CPU-visible buffer. Writes in place when src and dst are the same range and the block sizes are equal. The caller orders it after the writes of src and
// before the reads of dst (barriers). 0 when encoded
int nvn_bctc_gpu_encode_m4(id<MTL4ComputeCommandEncoder> enc, id<MTL4ArgumentTable> table, id<MTLBuffer> params, size_t params_off,
                           id<MTLBuffer> src, uint64_t src_off, size_t src_row, size_t src_img, id<MTLBuffer> dst, uint64_t dst_off, size_t dst_row, size_t dst_img,
                           uint32_t nbx, uint32_t nby, uint32_t nbz, int kind);
