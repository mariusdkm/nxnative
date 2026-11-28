// NVNformat → Metal pixel format + component remapping. Pure C, no dependency on Metal headers (values taken from the SDK's MTLPixelFormat.h / MTLTexture.h, iOS 26.5 SDK).
#pragma once
#include <stdint.h>

// MTLTextureSwizzle values
enum { NVN_SWZ_ZERO = 0, NVN_SWZ_ONE = 1, NVN_SWZ_R = 2, NVN_SWZ_G = 3, NVN_SWZ_B = 4, NVN_SWZ_A = 5 };

// Returns: 1 = exact match (data uploaded as is);
//          2 = substitute (precision / bit order / read mode differs: upload needs conversion or the shader must read differently; per-format handling is in the table comments in nvn_fmt_mtl.c);
//          0 = no Metal counterpart (*mtl is set to 0; handling is in the table comments, mainly expanding 3-component formats to 4 components on upload).
// swz gives, for each of the four output components r/g/b/a, which source component to take (MTLTextureSwizzleChannels order); may be NULL.
int nvn_fmt_to_mtl(int nvn_format, uint32_t *mtl_pixel_format, uint8_t swz[4]);
// native 0 (mtl_init, on a GPU without BC formats or with DM_NO_BC=1): BC1–BC7 / BC6H map, as substitutes, to the formats of their 2D transcoding (nvn_bctc_mtl). Default 1
void nvn_fmt_set_bc(int native);
// nvn_fmt_to_mtl, except that after nvn_fmt_set_bc(0) a BC format of a 3D texture (is3d) takes its 3D transcoding's format and swizzle (ASTC 4x4: nvn_bctc_mtl)
int nvn_fmt_to_mtl_tex(int nvn_format, int is3d, uint32_t *mtl_pixel_format, uint8_t swz[4]);
