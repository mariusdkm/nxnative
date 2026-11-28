// nvn_bctc.h: the format mapping, and the transcoder dm/gfx/msl/bctc.metal included as C. See dm/gfx/tex/README.md, "BC textures".
#include "nvn_bctc.h"
#include "../msl/bctc.metal"

enum {   // MTLPixelFormat (MTLPixelFormat.h)
    EAC_R11Unorm = 170, EAC_R11Snorm = 172, EAC_RG11Unorm = 174, EAC_RG11Snorm = 176, EAC_RGBA8 = 178, EAC_RGBA8_sRGB = 179,
    ETC2_RGB8 = 180, ETC2_RGB8_sRGB = 181, ETC2_RGB8A1 = 182, ETC2_RGB8A1_sRGB = 183, ASTC_4x4_sRGB = 186, ASTC_4x4_LDR = 204, ASTC_4x4_HDR = 222,
};
enum { SWZ_ZERO = 0, SWZ_ONE = 1, SWZ_R = 2, SWZ_G = 3, SWZ_B = 4, SWZ_A = 5 };   // MTLTextureSwizzle

// NVN: 0x41 RGB_DXT1, 0x42 RGBA_DXT1, 0x43 DXT3, 0x44 DXT5, 0x45–0x48 the same in sRGB, 0x49 / 0x4A BC4 unsigned / signed, 0x4B / 0x4C BC5, 0x4D / 0x4E BC7 (sRGB),
// 0x4F / 0x50 BC6H signed / unsigned. A 3D texture takes ASTC 4x4 (Metal has no 3D ETC2 / EAC texture); a signed BC4 / BC5 there loses its negative half (ASTC has
// no signed form), the one case transcoding cannot keep
int nvn_bctc_kind(uint32_t f, int is3d) {
    int s = f >= 0x45 && f <= 0x48 ? BT_SRGB : 0;
    switch (f) {
    case 0x41: case 0x45: return (is3d ? BT_ASTC_BC1 : BT_ETC_RGB) | s;
    case 0x42: case 0x46: return (is3d ? BT_ASTC_BC1A : BT_ETC_RGBA1) | s;
    case 0x43: case 0x47: return (is3d ? BT_ASTC_BC2 : BT_ETC_EAC2) | s;
    case 0x44: case 0x48: return (is3d ? BT_ASTC_BC3 : BT_ETC_EAC3) | s;
    case 0x49: return is3d ? BT_ASTC_BC4 : BT_EAC_R;
    case 0x4A: return is3d ? BT_ASTC_BC4 | BT_SNORM : BT_EAC_RS;
    case 0x4B: return is3d ? BT_ASTC_BC5 : BT_EAC_RG;
    case 0x4C: return is3d ? BT_ASTC_BC5 | BT_SNORM : BT_EAC_RGS;
    case 0x4D: return BT_ASTC_BC7;
    case 0x4E: return BT_ASTC_BC7 | BT_SRGB;
    case 0x4F: return BT_ASTC_BC6S;
    case 0x50: return BT_ASTC_BC6U;
    default: return 0;
    }
}

uint32_t nvn_bctc_mtl(int kind, uint8_t swz[4]) {
    int k = kind & 0xff, s = (kind & BT_SRGB) != 0;
    if (swz) { swz[0] = SWZ_R; swz[1] = SWZ_G; swz[2] = SWZ_B; swz[3] = SWZ_A; }
    switch (k) {
    case BT_ETC_RGB: if (swz) swz[3] = SWZ_ONE; return s ? ETC2_RGB8_sRGB : ETC2_RGB8;
    case BT_ETC_RGBA1: return s ? ETC2_RGB8A1_sRGB : ETC2_RGB8A1;
    case BT_ETC_EAC2: case BT_ETC_EAC3: return s ? EAC_RGBA8_sRGB : EAC_RGBA8;
    case BT_EAC_R: return EAC_R11Unorm;
    case BT_EAC_RS: return EAC_R11Snorm;
    case BT_EAC_RG: return EAC_RG11Unorm;
    case BT_EAC_RGS: return EAC_RG11Snorm;
    case BT_ASTC_BC6U: case BT_ASTC_BC6S: return ASTC_4x4_HDR;
    case BT_ASTC_BC1: if (swz) swz[3] = SWZ_ONE; return s ? ASTC_4x4_sRGB : ASTC_4x4_LDR;
    case BT_ASTC_BC4: if (swz) { swz[1] = swz[2] = SWZ_ZERO; swz[3] = SWZ_ONE; } return ASTC_4x4_LDR;
    case BT_ASTC_BC5: if (swz) { swz[2] = SWZ_ZERO; swz[3] = SWZ_ONE; } return ASTC_4x4_LDR;
    case BT_ASTC_BC7: case BT_ASTC_BC1A: case BT_ASTC_BC2: case BT_ASTC_BC3: return s ? ASTC_4x4_sRGB : ASTC_4x4_LDR;
    default: return 0;
    }
}

int nvn_bctc_src_bytes(int kind) { return bt_src_bytes(kind); }
int nvn_bctc_dst_bytes(int kind) { return bt_dst_bytes(kind); }
void nvn_bctc_zero(int kind, uint8_t blk[16]) { uint8_t z[16] = {0}; for (int i = 0; i < 16; i++) blk[i] = 0; bt_transcode(kind, z, blk); }
int nvn_bctc_copy_kind(int block_bytes) { return block_bytes == 8 ? BT_COPY8 : block_bytes == 16 ? BT_COPY16 : 0; }

void nvn_bctc_cpu(int kind, const uint8_t *src, size_t src_row, size_t src_img, uint8_t *dst, size_t dst_row, size_t dst_img, uint32_t nbx, uint32_t nby, uint32_t nbz) {
    int sb = bt_src_bytes(kind), db = bt_dst_bytes(kind);
    for (uint32_t z = 0; z < nbz; z++)
        for (uint32_t y = 0; y < nby; y++)
            for (uint32_t x = 0; x < nbx; x++) {
                uint8_t s[16], d[16];
                const uint8_t *sp = src + z * src_img + y * src_row + (size_t)x * sb;
                for (int i = 0; i < sb; i++) s[i] = sp[i];   // a copy: src and dst may be the same block
                bt_transcode(kind, s, d);
                uint8_t *dp = dst + z * dst_img + y * dst_row + (size_t)x * db;
                for (int i = 0; i < db; i++) dp[i] = d[i];
            }
}
