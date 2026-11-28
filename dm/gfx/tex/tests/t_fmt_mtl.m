// Format table verification by actual creation: for every NVN format 0x01–0x9C take the mapping and actually create a 2D texture (with component remapping) on the local MTLDevice, counting how many can be created.
// Criterion: every format with a non-zero mapping is created (newTextureWithDescriptor non-nil); also verify that every NVN format with sRGB in its name lands on a Metal _sRGB format.
// Twice: with BC formats, and without (nvn_fmt_set_bc(0)), where each BC format's 3D mapping (nvn_fmt_to_mtl_tex with is3d) is also created as a 3D texture: its block keeps
// its size or takes ASTC 4x4's 16 bytes, BC4 reads (R, 0, 0, 1) and BC5 (R, G, 0, 1); every other nvn_fmt_to_mtl_tex mapping must be nvn_fmt_to_mtl's.
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>
#include "../nvn_fmt_mtl.h"
#include "../nvn_bctc.h"
static int is_srgb(uint32_t m) { return m == 71 || m == 81 || m == 131 || m == 133 || m == 135 || m == 153 || m == 179 || m == 181 || m == 183 || (m >= 186 && m <= 200); }
static int run(id<MTLDevice> dev, int native) {
    nvn_fmt_set_bc(native);
    int mapped = 0, ok = 0, exact = 0, sub = 0, none = 0, bad_srgb = 0, bad3d = 0;
    static const int srgb[] = {0x37, 0x38, 0x45, 0x46, 0x47, 0x48, 0x4E, 0x9B, 0x9C};
    for (int f = 0x01; f <= 0x9C; f++) {
        uint32_t m; uint8_t s[4]; int k = nvn_fmt_to_mtl(f, &m, s);
        if (!k) { none++; continue; }
        mapped++; k == 1 ? exact++ : sub++;
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)m width:120 height:120 mipmapped:NO];
        d.swizzle = MTLTextureSwizzleChannelsMake(s[0], s[1], s[2], s[3]);
        BOOL depth = m >= 250 && m <= 262;
        d.storageMode = depth ? MTLStorageModePrivate : MTLStorageModeShared;
        d.usage = MTLTextureUsageShaderRead | (depth ? MTLTextureUsageRenderTarget : 0);
        if (depth) d.swizzle = MTLTextureSwizzleChannelsDefault;     // remapping is not allowed for depth formats
        id<MTLTexture> t = [dev newTextureWithDescriptor:d];
        if (t) ok++; else printf("cannot create NVN %#x → MTL %u\n", f, m);
        if (!native && f >= 0x41 && f <= 0x50) {   // the 3D mapping of a BC format
            int kind = nvn_bctc_kind((uint32_t)f, 1); uint8_t s3[4]; uint32_t m3 = 0; nvn_fmt_to_mtl_tex(f, 1, &m3, s3);
            MTLTextureDescriptor *d3 = [MTLTextureDescriptor new];
            d3.textureType = MTLTextureType3D; d3.pixelFormat = (MTLPixelFormat)m3; d3.width = d3.height = 32; d3.depth = 8; d3.storageMode = MTLStorageModePrivate; d3.usage = MTLTextureUsageShaderRead;
            d3.swizzle = MTLTextureSwizzleChannelsMake(s3[0], s3[1], s3[2], s3[3]);
            int sb = nvn_bctc_src_bytes(kind), db = nvn_bctc_dst_bytes(kind);
            if (!m3 || m3 != nvn_bctc_mtl(kind, NULL) || ![dev newTextureWithDescriptor:d3] || (db != sb && db != 16)) { printf("3D NVN %#x → MTL %u (%d → %d bytes a block) fails\n", f, m3, sb, db); bad3d++; }
            // BC4 / BC5 are encoded into ASTC as (R, R, R, 1) / (R, G, 0, 1) (bt_transcode): the swizzle reads G and B (B) as 0 and A as 1; the format's own a = 1 (RGB_DXT1) stays
            static const uint8_t k_bc4[4] = {NVN_SWZ_R, NVN_SWZ_ZERO, NVN_SWZ_ZERO, NVN_SWZ_ONE}, k_bc5[4] = {NVN_SWZ_R, NVN_SWZ_G, NVN_SWZ_ZERO, NVN_SWZ_ONE};
            const uint8_t *want = f == 0x49 || f == 0x4A ? k_bc4 : f == 0x4B || f == 0x4C ? k_bc5 : s;
            if (memcmp(s3, want, 4)) { printf("3D NVN %#x swizzle %d %d %d %d, want %d %d %d %d\n", f, s3[0], s3[1], s3[2], s3[3], want[0], want[1], want[2], want[3]); bad3d++; }
            int k2 = nvn_bctc_kind((uint32_t)f, 0);
            if (nvn_bctc_src_bytes(k2) != nvn_bctc_dst_bytes(k2)) { printf("2D NVN %#x changes block size\n", f); bad3d++; }
        }
        { uint32_t m2 = 0; uint8_t s2[4]; nvn_fmt_to_mtl_tex(f, 0, &m2, s2);   // a 2D texture's mapping, and a 3D one's of any format but a BC format without BC: nvn_fmt_to_mtl's
          uint32_t mz = 0; uint8_t sz[4]; nvn_fmt_to_mtl_tex(f, 1, &mz, sz);
          if (m2 != m || memcmp(s2, s, 4) || (!(!native && f >= 0x41 && f <= 0x50) && (mz != m || memcmp(sz, s, 4)))) { printf("nvn_fmt_to_mtl_tex NVN %#x differs from nvn_fmt_to_mtl\n", f); bad3d++; } }
    }
    for (unsigned i = 0; i < sizeof srgb / sizeof *srgb; i++) {
        uint32_t m; nvn_fmt_to_mtl(srgb[i], &m, NULL);
        if (!is_srgb(m)) { printf("sRGB did not land on _sRGB: %#x → %u\n", srgb[i], m); bad_srgb++; }
    }
    for (int f = 0x87; f <= 0x94; f++) { uint32_t m; nvn_fmt_to_mtl(f, &m, NULL); if (m < 186 || m > 200) { printf("ASTC sRGB did not land on _sRGB: %#x → %u\n", f, m); bad_srgb++; } }
    printf("%s: mapped (nonzero): %d (exact %d, substitute %d), no match %d, total %d; actually created %d/%d; sRGB violations %d; 3D BC mapping failures %d\n", native ? "with BC" : "without BC",
           mapped, exact, sub, none, 0x9C, ok, mapped, bad_srgb, bad3d);
    return ok == mapped && !bad_srgb && !bad3d;
}
int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        printf("device %s\n", dev.name.UTF8String);
        int a = run(dev, 1), b = run(dev, 0);
        return a && b ? 0 : 1;
    }
}
