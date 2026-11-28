// BC blocks transcoded on the CPU into ETC2 / EAC / ASTC blocks for GPUs without BC formats (MTLDevice.supportsBCTextureCompression false), and the Metal format each
// is stored in. Pure C, no Metal headers. See dm/gfx/tex/README.md, "BC textures".
#pragma once
#include <stddef.h>
#include <stdint.h>

// The transcoding of NVN format f (0x41–0x50) in a texture that is 3D or not; 0 for a format that is not BC
int nvn_bctc_kind(uint32_t f, int is3d);
// The Metal pixel format a kind is stored in, and the swizzle it is sampled with (MTLTextureSwizzleChannels order; NULL allowed)
uint32_t nvn_bctc_mtl(int kind, uint8_t swz[4]);
// Bytes per 4x4 block of the BC source and of the stored block (equal except for 3D BC1 / BC4, 8 → 16)
int nvn_bctc_src_bytes(int kind);
int nvn_bctc_dst_bytes(int kind);
// nbx × nby × nbz blocks from src (rows src_row, images src_img bytes apart) into dst; src and dst may be the same memory when the block sizes are equal
void nvn_bctc_cpu(int kind, const uint8_t *src, size_t src_row, size_t src_img, uint8_t *dst, size_t dst_row, size_t dst_img, uint32_t nbx, uint32_t nby, uint32_t nbz);
// The stored block an all-zero BC block of a kind becomes (dst_bytes of it): what a texture stored that way starts as, since new Switch memory reads 0. An all-zero block of the
// target format is not that: an all-zero ASTC block is an error block (magenta), an all-zero ETC2 one (2, 2, 2)
void nvn_bctc_zero(int kind, uint8_t blk[16]);
// The kind that moves blocks of 8 or 16 bytes as they are (the GPU kernel's strided block copy); 0 for another size
int nvn_bctc_copy_kind(int block_bytes);
