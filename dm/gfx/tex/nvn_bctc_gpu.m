// The GPU side of the BC transcoder (nvn_bctc_gpu.h). See dm/gfx/tex/README.md, "BC textures".
#import "nvn_bctc_gpu.h"
#import "../nvn/host_msl.h"

static id<MTLComputePipelineState> g_bctc;

int nvn_bctc_gpu_init(id<MTLDevice> dev) {
    if (g_bctc) return 0;
    if (!dev) return -1;
    NSError *e = nil;
    id<MTLLibrary> lib = host_msl_lib(dev, nil, "bctc", &e);   // compiled when the host is built (dm/gfx/msl/bctc.metal)
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"bctc"] : nil;
    if (fn) g_bctc = [dev newComputePipelineStateWithFunction:fn error:&e];
    return g_bctc ? 0 : -1;
}

int nvn_bctc_gpu_encode_m4(id<MTL4ComputeCommandEncoder> enc, id<MTL4ArgumentTable> table, id<MTLBuffer> params, size_t params_off,
                           id<MTLBuffer> src, uint64_t src_off, size_t src_row, size_t src_img, id<MTLBuffer> dst, uint64_t dst_off, size_t dst_row, size_t dst_img,
                           uint32_t nbx, uint32_t nby, uint32_t nbz, int kind) {
    if (!g_bctc || !enc || !table || !params || !src || !dst || !kind || params_off + 64 > params.length) return -1;
    if (!nbx || !nby || !nbz) return 0;
    struct { uint64_t src, dst; uint32_t src_row, src_img, dst_row, dst_img, nbx, nby, nbz, kind; } p = {
        src.gpuAddress + src_off, dst.gpuAddress + dst_off, (uint32_t)src_row, (uint32_t)src_img, (uint32_t)dst_row, (uint32_t)dst_img, nbx, nby, nbz, (uint32_t)kind };
    memcpy((uint8_t *)params.contents + params_off, &p, sizeof p);
    [enc setArgumentTable:table];
    [enc setComputePipelineState:g_bctc];
    [table setAddress:params.gpuAddress + params_off atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((nbx + 7) / 8, (nby + 7) / 8, nbz) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    return 0;
}
