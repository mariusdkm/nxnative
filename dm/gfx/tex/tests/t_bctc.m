// The BC transcoder (dm/gfx/msl/bctc.metal through nvn_bctc.c and nvn_bctc_gpu.m). Needs a Metal device with BC, ETC2 / EAC and ASTC (HDR) formats (an Apple silicon
// Mac); no game files. See dm/gfx/tex/README.md, "BC textures".
//   A  decoders: every BC format's decoder against bcdec (third_party/bcdec), bit for bit, on random blocks and on the encoded test images; and bcdec against the GPU's
//      own BC decoder, within each format's tolerance (tol)
//   B  transcoding: test images encoded to each BC format, transcoded on the CPU and on the GPU, decoded by the GPU's ETC2 / EAC / ASTC decoder and compared with the BC
//      decode: PSNR at or above each format's threshold (k_min), CPU and GPU within 0.5 dB; 3D textures through the host's swizzle, its constant channels exact
//   D  zero blocks: every kind's transcoded all-zero BC block decodes to the BC decode of zeros, not ASTC's error colour; the block copy kinds leave blocks as they are
//   C  speed in MB/s of BC input, on one CPU core and on the GPU
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#define BCDEC_IMPLEMENTATION
#define BCDEC_BC4BC5_PRECISE
#include "third_party/bcdec/bcdec.h"
#define STB_DXT_IMPLEMENTATION
#include "third_party/stb_dxt/stb_dxt.h"
#include "third_party/bc7enc/bc7enc.h"
#include "../../msl/bctc.metal"
#include "../nvn_bctc.h"

static int g_fail;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL: " __VA_ARGS__); printf("\n"); g_fail++; } } while (0)
static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return (uint32_t)(g_rng >> 16); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// ---------- test images (W x H, deterministic) ----------
enum { W = 256, H = 256, NBX = W / 4, NBY = H / 4, NB = NBX * NBY };
static float vnoise(float x, float y, uint32_t seed) {   // value noise
    int xi = (int)floorf(x), yi = (int)floorf(y); float fx = x - xi, fy = y - yi;
    #define HV(a, b) ((float)(((uint32_t)((a) * 73856093) ^ (uint32_t)((b) * 19349663) ^ seed) * 2654435761u >> 8) / 16777216.0f)
    float a = HV(xi, yi), b = HV(xi + 1, yi), c = HV(xi, yi + 1), d = HV(xi + 1, yi + 1);
    #undef HV
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy;
}
static float fbm(float x, float y, uint32_t s) { float v = 0, a = 0.5f; for (int o = 0; o < 5; o++) { v += a * vnoise(x, y, s + o); x *= 2; y *= 2; a *= 0.5f; } return v; }
static uint8_t u8(float v) { return (uint8_t)fminf(fmaxf(v * 255 + 0.5f, 0), 255); }
// Four quadrants: smooth gradients, a noise texture (photographic detail), hard edges (shapes, a checker, thin lines), a normal map; alpha: a ramp, a cut-out and noise
static void make_ldr(uint8_t *img, int alpha) {
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        float u = (float)x / W, v = (float)y / H, r, g, b, a = 1;
        int q = (x >= W / 2) + 2 * (y >= H / 2);
        if (q == 0) { r = u * 2; g = v * 2; b = 0.5f + 0.5f * sinf(u * 20) * cosf(v * 13); }
        else if (q == 1) { r = fbm(x / 16.0f, y / 16.0f, 1); g = 0.8f * fbm(x / 12.0f, y / 12.0f, 7); b = 0.3f + 0.4f * fbm(x / 7.0f, y / 7.0f, 3); }
        else if (q == 2) {
            float cx = x - 64.0f, cy = y - 192.0f; int in = cx * cx + cy * cy < 40 * 40;
            r = in ? 0.9f : ((x / 8 + y / 8) & 1) ? 0.2f : 0.7f; g = in ? 0.1f : (y % 16 < 2 ? 1.0f : 0.4f); b = (x % 23 < 3) ? 0.95f : in ? 0.3f : 0.15f;
        } else { float nx = fbm(x / 10.0f, y / 10.0f, 5) - 0.5f, ny = fbm(x / 10.0f, y / 10.0f, 9) - 0.5f, nz = sqrtf(fmaxf(0, 1 - nx * nx - ny * ny)); r = nx * 0.5f + 0.5f; g = ny * 0.5f + 0.5f; b = nz; }
        if (alpha) a = q == 0 ? u * 2 : q == 1 ? fbm(x / 9.0f, y / 9.0f, 11) * 1.3f - 0.1f : q == 2 ? (((x / 16) ^ (y / 16)) & 1 ? 1.0f : 0.0f) : 0.5f + 0.5f * sinf(x * 0.3f);
        uint8_t *p = img + 4 * (y * W + x); p[0] = u8(r); p[1] = u8(g); p[2] = u8(b); p[3] = u8(a);
    }
}
// HDR: a sky-like gradient over 12 stops, coloured noise and bright highlights (values 0.001 to 2000)
static uint16_t f2h(float f) { __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { __fp16 h; memcpy(&h, &u, 2); return (float)h; }
static void make_hdr(float *img) {
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        float u = (float)x / W, v = (float)y / H, e = exp2f(-10 + 12 * u + 2 * fbm(x / 20.0f, y / 20.0f, 4)), *p = img + 3 * (y * W + x);
        p[0] = e * (0.6f + 0.4f * v); p[1] = e * (0.7f + 0.3f * fbm(x / 8.0f, y / 8.0f, 2)); p[2] = e * (1.0f - 0.5f * v);
        float dx = x - 180.0f, dy = y - 60.0f; if (dx * dx + dy * dy < 100) { p[0] = 2000; p[1] = 1500; p[2] = 900; }
    }
}

// ---------- BC encoders for the test images ----------
static void block_px(const uint8_t *img, int bx, int by, uint8_t *px) { for (int i = 0; i < 16; i++) memcpy(px + 4 * i, img + 4 * ((by * 4 + i / 4) * W + bx * 4 + i % 4), 4); }
// BC6H mode 11 (one region, 10-bit endpoints, 4-bit indices): endpoints along the box diagonal
static void bc6h_enc(const float *img, int bx, int by, int sgn, uint8_t *o) {
    float px[16][3], lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
    for (int i = 0; i < 16; i++) for (int c = 0; c < 3; c++) { float v = img[3 * ((by * 4 + i / 4) * W + bx * 4 + i % 4) + c]; px[i][c] = v; lo[c] = fminf(lo[c], v); hi[c] = fmaxf(hi[c], v); }
    int e[2][3];
    for (int c = 0; c < 3; c++) {   // a half value h decodes from a 10-bit v as about v * 31 (unsigned) or v * 62 (signed, positive values)
        float s = sgn ? 62.0f : 31.0f; int mx = sgn ? 510 : 1023;
        e[0][c] = (int)fminf(fmaxf(roundf(f2h(lo[c]) / s), 0), mx); e[1][c] = (int)fminf(fmaxf(roundf(f2h(hi[c]) / s), 0), mx);
    }
    uint32_t w[4] = {0, 0, 0, 0}; int pos = 0;
    #define PUT(v, n) do { for (int k_ = 0; k_ < (n); k_++, pos++) if (((v) >> k_) & 1) w[pos >> 5] |= 1u << (pos & 31); } while (0)
    PUT(3, 5);
    for (int c = 0; c < 3; c++) PUT(e[0][c], 10);
    for (int c = 0; c < 3; c++) PUT(e[1][c], 10);
    float ax[3], l2 = 0; for (int c = 0; c < 3; c++) { ax[c] = hi[c] - lo[c]; l2 += ax[c] * ax[c]; }
    int idx[16];
    for (int i = 0; i < 16; i++) { float t = 0; for (int c = 0; c < 3; c++) t += (px[i][c] - lo[c]) * ax[c]; idx[i] = l2 > 0 ? (int)fminf(fmaxf(roundf(t / l2 * 15), 0), 15) : 0; }
    if (idx[0] >= 8) { for (int c = 0; c < 3; c++) { int t = e[0][c]; e[0][c] = e[1][c]; e[1][c] = t; } for (int i = 0; i < 16; i++) idx[i] = 15 - idx[i];   // the anchor's top bit is 0
        memset(w, 0, sizeof w); pos = 0; PUT(3, 5); for (int c = 0; c < 3; c++) PUT(e[0][c], 10); for (int c = 0; c < 3; c++) PUT(e[1][c], 10); }
    for (int i = 0; i < 16; i++) PUT(idx[i], i ? 4 : 3);
    #undef PUT
    memcpy(o, w, 16);
}
// Formats: the NVN number, block bytes, and how the test images become blocks
typedef struct { uint32_t nvn; const char *name; int bb; } fmt_t;
static const fmt_t k_fmts[] = {{0x41, "BC1 RGB", 8}, {0x42, "BC1 RGBA", 8}, {0x43, "BC2", 16}, {0x44, "BC3", 16}, {0x49, "BC4", 8}, {0x4A, "BC4 signed", 8},
                               {0x4B, "BC5", 16}, {0x4C, "BC5 signed", 16}, {0x4D, "BC7", 16}, {0x4E, "BC7 sRGB", 16}, {0x50, "BC6H", 16}, {0x4F, "BC6H signed", 16}};
enum { NF = sizeof k_fmts / sizeof *k_fmts };
static uint8_t g_ldr[W * H * 4], g_ldra[W * H * 4]; static float g_hdr[W * H * 3];
static void encode_image(uint32_t f, uint8_t *out) {   // NB blocks
    for (int b = 0; b < NB; b++) {
        int bx = b % NBX, by = b / NBX; uint8_t px[64], *o = out + b * (f == 0x41 || f == 0x42 || f == 0x49 || f == 0x4A ? 8 : 16);
        const uint8_t *src = f == 0x42 || f == 0x43 || f == 0x44 || f == 0x4D || f == 0x4E ? g_ldra : g_ldr;
        block_px(src, bx, by, px);
        switch (f) {
        case 0x41: stb_compress_dxt_block(o, px, 0, STB_DXT_HIGHQUAL); break;
        case 0x42: {   // BC1 with punch-through: blocks with a transparent texel take the three-colour mode (index 3 transparent), the colours a min / max line
            int tr = 0; for (int i = 0; i < 16; i++) tr |= px[4 * i + 3] < 128;
            if (!tr) { stb_compress_dxt_block(o, px, 0, STB_DXT_HIGHQUAL); uint16_t c0 = o[0] | o[1] << 8, c1 = o[2] | o[3] << 8; if (c0 < c1) { /* stb wrote the 3-colour order: keep */ } break; }
            int lo = 0, hi = 0, lum[16]; for (int i = 0; i < 16; i++) { lum[i] = px[4 * i] * 2 + px[4 * i + 1] * 4 + px[4 * i + 2]; if (px[4 * i + 3] >= 128) { if (!hi || lum[i] > lum[hi - 1]) hi = i + 1; if (!lo || lum[i] < lum[lo - 1]) lo = i + 1; } }
            uint16_t ca = 0, cb = 0;
            if (lo) { const uint8_t *p = px + 4 * (lo - 1); ca = (p[0] >> 3) << 11 | (p[1] >> 2) << 5 | p[2] >> 3; p = px + 4 * (hi - 1); cb = (p[0] >> 3) << 11 | (p[1] >> 2) << 5 | p[2] >> 3; }
            if (ca > cb) { uint16_t t = ca; ca = cb; cb = t; }   // c0 <= c1: three colours + transparent
            o[0] = ca; o[1] = ca >> 8; o[2] = cb; o[3] = cb >> 8;
            uint32_t ix = 0;
            for (int i = 0; i < 16; i++) { int s = px[4 * i + 3] < 128 ? 3 : lo ? (lum[i] * 3 < lum[lo - 1] * 2 + lum[hi - 1] ? 0 : lum[i] * 3 < lum[lo - 1] + 2 * lum[hi - 1] ? 2 : 1) : 0; ix |= (uint32_t)s << (2 * i); }
            o[4] = ix; o[5] = ix >> 8; o[6] = ix >> 16; o[7] = ix >> 24; break; }
        case 0x43: stb_compress_dxt_block(o + 8, px, 0, STB_DXT_HIGHQUAL); for (int i = 0; i < 8; i++) o[i] = (px[8 * i + 3] * 15 + 127) / 255 | ((px[8 * i + 7] * 15 + 127) / 255) << 4; break;
        case 0x44: stb_compress_dxt_block(o, px, 1, STB_DXT_HIGHQUAL); break;
        case 0x49: case 0x4A: { uint8_t r[16]; for (int i = 0; i < 16; i++) r[i] = px[4 * i]; stb_compress_bc4_block(o, r); if (f == 0x4A) { o[0] ^= 0x80; o[1] ^= 0x80; } break; }   // signed: endpoints less 128
        case 0x4B: case 0x4C: { uint8_t rg[32]; for (int i = 0; i < 16; i++) { rg[2 * i] = px[4 * i]; rg[2 * i + 1] = px[4 * i + 1]; } stb_compress_bc5_block(o, rg); if (f == 0x4C) { o[0] ^= 0x80; o[1] ^= 0x80; o[8] ^= 0x80; o[9] ^= 0x80; } break; }
        case 0x4D: case 0x4E: { bc7enc_compress_block_params p; bc7enc_compress_block_params_init(&p); p.m_uber_level = 1; p.m_perceptual = 0; bc7enc_compress_block(o, px, &p); break; }
        case 0x4F: case 0x50: bc6h_enc(g_hdr, bx, by, f == 0x4F, o); break;
        }
    }
}

// ---------- A: decoders ----------
// bcdec's decode of one block in the layout bctc.metal's decoders produce: RGBA8 (BC1-3, BC7), 8-bit BC4 / BC5 values as ints, BC6H half RGB
static int dec_compare(uint32_t f, const uint8_t *blk) {
    uint8_t a[64], b[64]; int ai[32], bi[32]; uint16_t ah[48], bh[48];
    switch (f) {
    case 0x41: case 0x42: bcdec_bc1(blk, a, 16); bt_dec_bc1(blk, b, 0); return memcmp(a, b, 64);
    case 0x43: bcdec_bc2(blk, a, 16); bt_dec_bc2(blk, b); return memcmp(a, b, 64);
    case 0x44: bcdec_bc3(blk, a, 16); bt_dec_bc3(blk, b); return memcmp(a, b, 64);
    case 0x49: case 0x4A: { int8_t s[16]; bcdec_bc4(blk, s, 4, f == 0x4A); for (int i = 0; i < 16; i++) ai[i] = f == 0x4A ? s[i] : (uint8_t)s[i]; bt_dec_a8(blk, bi, f == 0x4A, 1); return memcmp(ai, bi, 64); }
    case 0x4B: case 0x4C: { int8_t s[32]; bcdec_bc5(blk, s, 8, f == 0x4C); for (int i = 0; i < 32; i++) ai[(i & 1) * 16 + i / 2] = f == 0x4C ? s[i] : (uint8_t)s[i];
        bt_dec_a8(blk, bi, f == 0x4C, 1); bt_dec_a8(blk + 8, bi + 16, f == 0x4C, 1); return memcmp(ai, bi, 128); }
    case 0x4D: case 0x4E: { int m, s, n; bcdec_bc7(blk, a, 16); bt_dec_bc7(blk, b, &m, &s, &n); return memcmp(a, b, 64); }
    default: bcdec_bc6h_half(blk, ah, 12, f == 0x4F); bt_dec_bc6h(blk, bh, f == 0x4F); return memcmp(ah, bh, 96);
    }
}
// bcdec's decode as floats (RGBA): the reference image of a format
static void ref_decode(uint32_t f, const uint8_t *blk, float *px) {
    uint8_t c[64]; int v[32]; uint16_t h[48];
    switch (f) {
    case 0x41: bcdec_bc1(blk, c, 16); for (int i = 0; i < 16; i++) c[4 * i + 3] = 255; break;
    case 0x42: bcdec_bc1(blk, c, 16); break;
    case 0x43: bcdec_bc2(blk, c, 16); break;
    case 0x44: bcdec_bc3(blk, c, 16); break;
    case 0x4D: case 0x4E: bcdec_bc7(blk, c, 16); break;
    case 0x49: case 0x4A: case 0x4B: case 0x4C: {
        int sg = f == 0x4A || f == 0x4C; bt_dec_a8(blk, v, sg, 1); if (f >= 0x4B) bt_dec_a8(blk + 8, v + 16, sg, 1);
        for (int i = 0; i < 16; i++) { px[4 * i] = sg ? v[i] / 127.0f : v[i] / 255.0f; px[4 * i + 1] = f >= 0x4B ? (sg ? v[16 + i] / 127.0f : v[16 + i] / 255.0f) : 0; px[4 * i + 2] = 0; px[4 * i + 3] = 1; }
        return; }
    default: bcdec_bc6h_half(blk, h, 12, f == 0x4F); for (int i = 0; i < 16; i++) { for (int k = 0; k < 3; k++) px[4 * i + k] = h2f(h[3 * i + k]); px[4 * i + 3] = 1; } return;
    }
    for (int i = 0; i < 64; i++) px[i] = c[i] / 255.0f;
}

// ---------- GPU ----------
static id<MTLDevice> g_dev; static id<MTLCommandQueue> g_q; static id<MTLComputePipelineState> g_rd, g_rd3, g_bctc;
static const char k_rd_src[] =
"#include <metal_stdlib>\nusing namespace metal;\n"
"kernel void rd(texture2d<float, access::read> t [[texture(0)]], device float4 *o [[buffer(0)]], uint2 g [[thread_position_in_grid]]) { if (g.x < t.get_width() && g.y < t.get_height()) o[g.y * t.get_width() + g.x] = t.read(g); }\n"
"kernel void rd3(texture3d<float, access::read> t [[texture(0)]], device float4 *o [[buffer(0)]], uint3 g [[thread_position_in_grid]]) { if (g.x < t.get_width() && g.y < t.get_height() && g.z < t.get_depth()) o[(g.z * t.get_height() + g.y) * t.get_width() + g.x] = t.read(g); }\n";
// The GPU's decode of nb x nby blocks of Metal format pf (W x H texels, or a 3D texture of depth d) as RGBA floats, through swizzle sw (MTLTextureSwizzleChannels order; NULL: none)
static void gpu_decode(MTLPixelFormat pf, const uint8_t *blocks, int bb, int w, int h, int d, const uint8_t *sw, float *out) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor new];
    td.textureType = d > 1 ? MTLTextureType3D : MTLTextureType2D; td.pixelFormat = pf; td.width = w; td.height = h; td.depth = d; td.usage = MTLTextureUsageShaderRead; td.storageMode = MTLStorageModeShared;
    if (sw) td.swizzle = MTLTextureSwizzleChannelsMake(sw[0], sw[1], sw[2], sw[3]);
    id<MTLTexture> t = [g_dev newTextureWithDescriptor:td];
    size_t row = (size_t)(w / 4) * bb, img = row * (h / 4);
    [t replaceRegion:MTLRegionMake3D(0, 0, 0, w, h, d) mipmapLevel:0 slice:0 withBytes:blocks bytesPerRow:row bytesPerImage:img];
    id<MTLBuffer> ob = [g_dev newBufferWithLength:(size_t)w * h * d * 16 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [g_q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:d > 1 ? g_rd3 : g_rd]; [e setTexture:t atIndex:0]; [e setBuffer:ob offset:0 atIndex:0];
    [e dispatchThreads:MTLSizeMake(w, h, d) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)]; [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    memcpy(out, ob.contents, (size_t)w * h * d * 16);
}
// The bctc kernel over nb blocks (one row of blocks per NBX); returns the GPU time in seconds
static double gpu_transcode(int kind, const uint8_t *src, int nbx, int nby, uint8_t *dst) {
    int sb = nvn_bctc_src_bytes(kind), db = nvn_bctc_dst_bytes(kind);
    id<MTLBuffer> s = [g_dev newBufferWithBytes:src length:(size_t)nbx * nby * sb options:MTLResourceStorageModeShared], d = [g_dev newBufferWithLength:(size_t)nbx * nby * db options:MTLResourceStorageModeShared];
    struct { uint64_t src, dst; uint32_t src_row, src_img, dst_row, dst_img, nbx, nby, nbz, kind; } p = {s.gpuAddress, d.gpuAddress, (uint32_t)(nbx * sb), (uint32_t)(nbx * nby * sb), (uint32_t)(nbx * db), (uint32_t)(nbx * nby * db), (uint32_t)nbx, (uint32_t)nby, 1, (uint32_t)kind};
    id<MTLCommandBuffer> cb = [g_q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:g_bctc]; [e setBytes:&p length:sizeof p atIndex:0]; [e useResource:s usage:MTLResourceUsageRead]; [e useResource:d usage:MTLResourceUsageWrite];
    [e dispatchThreadgroups:MTLSizeMake((nbx + 7) / 8, (nby + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)]; [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    memcpy(dst, d.contents, (size_t)nbx * nby * db);
    return cb.GPUEndTime - cb.GPUStartTime;
}
static MTLPixelFormat bc_pf(uint32_t f) {
    switch (f) { case 0x41: case 0x42: return MTLPixelFormatBC1_RGBA; case 0x43: return MTLPixelFormatBC2_RGBA; case 0x44: return MTLPixelFormatBC3_RGBA; case 0x49: return MTLPixelFormatBC4_RUnorm;
                 case 0x4A: return MTLPixelFormatBC4_RSnorm; case 0x4B: return MTLPixelFormatBC5_RGUnorm; case 0x4C: return MTLPixelFormatBC5_RGSnorm; case 0x4D: case 0x4E: return MTLPixelFormatBC7_RGBAUnorm;
                 case 0x4F: return MTLPixelFormatBC6H_RGBFloat; default: return MTLPixelFormatBC6H_RGBUfloat; }
}
static int nch(uint32_t f) { return f == 0x49 || f == 0x4A ? 1 : f == 0x4B || f == 0x4C ? 2 : f == 0x41 || f >= 0x4F ? 3 : 4; }   // channels a format holds
// The error measure: LDR over 0..255 (all four channels, alpha only where the format has it; sRGB targets read back as linear are encoded again), HDR over x / (1 + x)
static float srgb_enc(float l) { l = fminf(fmaxf(l, 0), 1); return l <= 0.0031308f ? l * 12.92f : 1.055f * powf(l, 1 / 2.4f) - 0.055f; }
static double psnr(uint32_t f, const float *ref, const float *got, int n, int srgb) {
    double se = 0; int ch = nch(f), hdr = f >= 0x4F, sg = f == 0x4A || f == 0x4C;
    for (int i = 0; i < n; i++) for (int c = 0; c < ch; c++) {
        double a = ref[4 * i + c], b = got[4 * i + c];
        if (srgb && c < 3) b = srgb_enc((float)b);
        if (hdr) { a = a / (1 + a); b = b / (1 + b); } else if (sg) { a = (a + 1) * 127.5; b = (b + 1) * 127.5; } else { a *= 255; b *= 255; }
        se += (a - b) * (a - b);
    }
    double mse = se / ((double)n * ch), peak = hdr ? 1.0 : 255.0;
    return mse <= 0 ? 99.0 : 10 * log10(peak * peak / mse);
}

int main(void) { @autoreleasepool {
    g_dev = MTLCreateSystemDefaultDevice(); g_q = [g_dev newCommandQueue];
    printf("device %s (BC %d)\n", g_dev.name.UTF8String, g_dev.supportsBCTextureCompression);
    NSError *e = nil;
    id<MTLLibrary> rl = [g_dev newLibraryWithSource:@(k_rd_src) options:nil error:&e];
    g_rd = [g_dev newComputePipelineStateWithFunction:[rl newFunctionWithName:@"rd"] error:&e]; g_rd3 = [g_dev newComputePipelineStateWithFunction:[rl newFunctionWithName:@"rd3"] error:&e];
    NSString *src = [NSString stringWithContentsOfFile:@"../../msl/bctc.metal" encoding:NSUTF8StringEncoding error:&e];
    id<MTLLibrary> bl = src ? [g_dev newLibraryWithSource:src options:nil error:&e] : nil;
    g_bctc = bl ? [g_dev newComputePipelineStateWithFunction:[bl newFunctionWithName:@"bctc"] error:&e] : nil;
    if (!g_rd || !g_bctc) { printf("FAIL: pipelines: %s\n", e.localizedDescription.UTF8String); return 1; }
    bc7enc_compress_block_init();
    make_ldr(g_ldr, 0); make_ldr(g_ldra, 1); make_hdr(g_hdr);
    static uint8_t blocks[NF][NB * 16];
    for (int k = 0; k < NF; k++) encode_image(k_fmts[k].nvn, blocks[k]);

    // A: decoders against bcdec, and bcdec against the GPU
    printf("A decoders (bctc.metal vs bcdec, bit for bit; bcdec vs the GPU's BC decoder, max deviation)\n");
    for (int k = 0; k < NF; k++) {
        const fmt_t *f = &k_fmts[k]; int bad = 0, n = 0; uint8_t blk[16];
        for (int r = 0; r < 50000; r++, n++) { for (int i = 0; i < 16; i++) blk[i] = (uint8_t)rnd(); if (dec_compare(f->nvn, blk)) bad++; }
        for (int b = 0; b < NB; b++, n++) if (dec_compare(f->nvn, blocks[k] + b * f->bb)) bad++;
        CHECK(!bad, "%s: %d of %d blocks decode differently from bcdec", f->name, bad, n);
        static float ref[W * H * 4], hw[W * H * 4];
        for (int b = 0; b < NB; b++) { float px[64]; ref_decode(f->nvn, blocks[k] + b * f->bb, px); for (int i = 0; i < 16; i++) memcpy(ref + 4 * ((b / NBX * 4 + i / 4) * W + b % NBX * 4 + i % 4), px + 4 * i, 16); }
        gpu_decode(bc_pf(f->nvn), blocks[k], f->bb, W, H, 1, NULL, hw);
        double md = 0; int ch = nch(f->nvn);
        for (int i = 0; i < W * H; i++) for (int c = 0; c < ch; c++) {
            double d = f->nvn >= 0x4F ? fabs(f2h(ref[4 * i + c]) - (double)f2h(hw[4 * i + c])) : fabs(ref[4 * i + c] - hw[4 * i + c]) * (f->nvn == 0x4A || f->nvn == 0x4C ? 127 : 255);
            if (d > md) md = d;
        }
        // in FP16 steps for BC6H (2); in 8-bit (7-bit signed) steps otherwise, 2 for BC1-BC3, whose two interpolated colours the GPU rounds from 8-bit endpoints and bcdec
        // from the 5/6-bit ones (D3D's BC1 decode tolerance), 1 for the rest
        double tol = f->nvn >= 0x4F ? 2 : f->nvn <= 0x44 ? 2 : 1;
        printf("  %-12s %d blocks identical to bcdec; bcdec vs GPU max %.2f %s\n", f->name, n - bad, md, f->nvn >= 0x4F ? "FP16 steps" : "steps");
        CHECK(md <= tol, "%s: bcdec differs from the GPU's decoder by %.2f (tolerance %.0f)", f->name, md, tol);
    }

    // B: transcoding quality, CPU and GPU, decoded by the GPU
    static const double k_min[NF] = {33, 33, 33, 33, 44, 44, 44, 44, 36, 36, 30, 30};   // PSNR thresholds (dB), per format in k_fmts order
    printf("B transcoding (PSNR of the GPU's decode of the transcoded blocks against the BC decode; HDR over x/(1+x))\n");
    double cpu_t[NF], gpu_t[NF];
    for (int k = 0; k < NF; k++) {
        const fmt_t *f = &k_fmts[k]; int kind = nvn_bctc_kind(f->nvn, 0), db = nvn_bctc_dst_bytes(kind); uint8_t sw[4];
        MTLPixelFormat pf = (MTLPixelFormat)nvn_bctc_mtl(kind, sw);
        static uint8_t tc[NB * 16], tg[NB * 16]; static float ref[W * H * 4], got[W * H * 4];
        double t0 = now(); nvn_bctc_cpu(kind, blocks[k], NBX * f->bb, NB * f->bb, tc, NBX * db, NB * db, NBX, NBY, 1); cpu_t[k] = now() - t0;
        gpu_t[k] = gpu_transcode(kind, blocks[k], NBX, NBY, tg);
        for (int b = 0; b < NB; b++) { float px[64]; ref_decode(f->nvn, blocks[k] + b * f->bb, px); for (int i = 0; i < 16; i++) memcpy(ref + 4 * ((b / NBX * 4 + i / 4) * W + b % NBX * 4 + i % 4), px + 4 * i, 16); }
        int same = 0; for (int b = 0; b < NB; b++) same += !memcmp(tc + b * db, tg + b * db, db);
        int srgb = (kind & BT_SRGB) && db == 16 && (kind & 0xff) >= BT_ASTC_BC7;
        gpu_decode(pf, tc, db, W, H, 1, NULL, got); double pc = psnr(f->nvn, ref, got, W * H, srgb);
        gpu_decode(pf, tg, db, W, H, 1, NULL, got); double pg = psnr(f->nvn, ref, got, W * H, srgb);
        printf("  %-12s → Metal format %3lu: CPU %.2f dB, GPU %.2f dB (%d of %d blocks identical), threshold %.0f dB\n", f->name, (unsigned long)pf, pc, pg, same, NB, k_min[k]);
        CHECK(pc >= k_min[k], "%s: CPU transcode PSNR %.2f below %.0f", f->name, pc, k_min[k]);
        CHECK(pg >= k_min[k] && fabs(pg - pc) < 0.5, "%s: GPU transcode PSNR %.2f (CPU %.2f)", f->name, pg, pc);
    }
    {   // a 3D texture: BC4, BC5 and BC7 into a 16x16x4 ASTC 3D texture, decoded per slice through the swizzle the host samples it with (nvn_bctc_mtl: BC4 as (R, 0, 0, 1),
        // BC5 as (R, G, 0, 1)), whose constant channels must be exact
        enum { D3 = 4 };
        static const uint32_t f3[3] = {0x49, 0x4B, 0x4D};
        for (int j = 0; j < 3; j++) {
            int kind = nvn_bctc_kind(f3[j], 1), sb = nvn_bctc_src_bytes(kind), db = nvn_bctc_dst_bytes(kind), k = f3[j] == 0x49 ? 4 : f3[j] == 0x4B ? 6 : 8; uint8_t sw[4];
            MTLPixelFormat pf = (MTLPixelFormat)nvn_bctc_mtl(kind, sw);
            static uint8_t s3[16 * 16 * D3], d3[16 * 16 * D3]; static float got[16 * 16 * D3 * 4], ref[16 * 16 * D3 * 4];
            for (int z = 0; z < D3; z++) for (int b = 0; b < 16; b++) memcpy(s3 + (z * 16 + b) * sb, blocks[k] + (z * NBX + b / 4 * NBX + b % 4) * sb, sb);   // 4x4 blocks per slice
            nvn_bctc_cpu(kind, s3, 4 * sb, 16 * sb, d3, 4 * db, 16 * db, 4, 4, D3);
            gpu_decode(pf, d3, db, 16, 16, D3, sw, got);
            for (int z = 0; z < D3; z++) for (int b = 0; b < 16; b++) { float px[64]; ref_decode(f3[j], s3 + (z * 16 + b) * sb, px);
                for (int i = 0; i < 16; i++) memcpy(ref + 4 * ((z * 16 + b / 4 * 4 + i / 4) * 16 + b % 4 * 4 + i % 4), px + 4 * i, 16); }
            double p = psnr(f3[j], ref, got, 16 * 16 * D3, 0);
            int bad = 0; for (int i = 0; i < 16 * 16 * D3; i++) for (int c = nch(f3[j]); c < 4; c++) bad += got[4 * i + c] != ref[4 * i + c];
            printf("  3D %-9s → Metal format %lu, a 16x16x%d texture: %.2f dB, %d constant channels off\n", k_fmts[k].name, (unsigned long)pf, D3, p, bad);
            CHECK(p >= k_min[k] - 2, "3D %s: PSNR %.2f", k_fmts[k].name, p);
            CHECK(!bad, "3D %s: %d channels the format does not hold read other than (.., 0, 0, 1)", k_fmts[k].name, bad);
        }
    }

    // D: the stored block of an all-zero BC block (nvn_bctc_zero), what a new texture stored without BC starts as: decoded by the GPU through the host's swizzle, it must be the
    // BC decode of zeros, 2D and 3D kinds alike, where an all-zero ASTC block is an error block (magenta)
    printf("D zero blocks (a new texture's content)\n");
    {
        static const uint8_t zero[16];
        float raw[64]; gpu_decode(MTLPixelFormatASTC_4x4_LDR, zero, 16, 4, 4, 1, NULL, raw);
        printf("  zero bytes as ASTC 4x4: %.2f %.2f %.2f %.2f (the error colour)\n", raw[0], raw[1], raw[2], raw[3]);
        CHECK(raw[0] > 0.5f && raw[2] > 0.5f, "zero bytes as ASTC 4x4 decode %.2f %.2f %.2f %.2f, not the error colour this test is about", raw[0], raw[1], raw[2], raw[3]);
        for (int k = 0; k < NF; k++) for (int is3d = 0; is3d < 2; is3d++) {
            uint32_t f = k_fmts[k].nvn; int kind = nvn_bctc_kind(f, is3d), db = nvn_bctc_dst_bytes(kind); uint8_t sw[4], blk[16]; float ref[64], got[64];
            MTLPixelFormat pf = (MTLPixelFormat)nvn_bctc_mtl(kind, sw);
            nvn_bctc_zero(kind, blk); ref_decode(f, zero, ref); gpu_decode(pf, blk, db, 4, 4, 1, sw, got);
            if (kind & BT_SNORM) for (int i = 0; i < 64; i++) ref[i] = fmaxf(ref[i], 0);   // ASTC has no signed form (nvn_bctc_kind)
            double md = 0; for (int i = 0; i < 64; i++) md = fmax(md, fabs(got[i] - ref[i]));
            printf("  %-12s %s → Metal format %3lu: %.2f %.2f %.2f %.2f, max deviation %.4f\n", k_fmts[k].name, is3d ? "3D" : "2D", (unsigned long)pf, got[0], got[1], got[2], got[3], md);
            CHECK(md <= 1.01 / 255, "%s %s: the zero block decodes %.2f %.2f %.2f %.2f, not %.2f %.2f %.2f %.2f", k_fmts[k].name, is3d ? "3D" : "2D", got[0], got[1], got[2], got[3], ref[0], ref[1], ref[2], ref[3]);
        }
        for (int bb = 8; bb <= 16; bb += 8) {   // the block copy a readback takes the storage's BC blocks with (nvn_bctc_copy_kind): the blocks as they are, on the GPU and the CPU
            static uint8_t out[NB * 16], outc[NB * 16]; const uint8_t *in = blocks[bb == 8 ? 4 : 8]; int ck = nvn_bctc_copy_kind(bb);
            gpu_transcode(ck, in, NBX, NBY, out); nvn_bctc_cpu(ck, in, NBX * bb, NB * bb, outc, NBX * bb, NB * bb, NBX, NBY, 1);
            CHECK(ck && !memcmp(out, in, (size_t)NB * bb) && !memcmp(outc, in, (size_t)NB * bb), "the %d-byte block copy changes the blocks", bb);
        }
    }

    // C: speed over the same images (CPU: one core; GPU: kernel time from the command buffer, over 64 copies of the image in one dispatch, as a large upload is)
    printf("C speed (MB/s of BC blocks)\n");
    for (int k = 0; k < NF; k++) {
        int kind = nvn_bctc_kind(k_fmts[k].nvn, 0), n = 64; size_t sz = (size_t)NB * k_fmts[k].bb;
        uint8_t *big = malloc(sz * n), *out = malloc(sz * n * 2);
        for (int i = 0; i < n; i++) memcpy(big + i * sz, blocks[k], sz);
        double t = gpu_transcode(kind, big, NBX, NBY * n, out);
        printf("  %-12s CPU %7.1f MB/s   GPU %8.1f MB/s (%zu MB in %.1f ms)\n", k_fmts[k].name, sz / 1e6 / cpu_t[k], sz * n / 1e6 / t, sz * n >> 20, t * 1e3);
        free(big); free(out);
    }
    printf(g_fail ? "%d FAILED\n" : "all passed\n", g_fail);
    return g_fail != 0;
} }
