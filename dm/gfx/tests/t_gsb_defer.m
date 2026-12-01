// Stores of passes into GPU textures' storage deferred to a batch (nvn_mtl.m gsbq_add): a run of passes into textures over storage the CPU can read lands its stores together, in
// the same command buffer, and each store still holds what its pass drew; GPU work over the stored bytes (a copy from them, a fill over them, a draw that reads them as memory) and
// the first pass that stores nothing land the queue before them, while work elsewhere leaves it queued. Mario Kart 8 Deluxe's reflection probes: 64 passes a frame into small cube
// textures (six faces as six attachments of one pass), each followed by a compute encoder of its own for its store.
#include "../nvn/nvn_mtl.m"
void *front_metal_layer(void) { return NULL; }
module_t *module_of(const void *p) { (void)p; return NULL; }
module_t *g_mod; int g_nmod;
void svc_thread_dump(void) {}
uint64_t now_ns(void) { return bp_now(); }
static int checks, failed;
#define CHECK(label, c) do { checks++; if (!(c)) { failed++; fprintf(stderr, "FAIL: %s\n", label); } } while (0)
enum { POOL = 1 << 20, SIZE = 64 };
static void *g_mem; static pool_t g_pool;
static const uint32_t CACHED = NVN_MEMORY_POOL_FLAGS_CPU_CACHED | NVN_MEMORY_POOL_FLAGS_GPU_CACHED;
static tex_t texture_at(uint64_t serial, uint64_t off, int target) {
    tex_t t = {.magic = MAGIC('T', 'E', 'X', 0), .serial = serial, .pool = &g_pool, .off = off, .mem = (uint8_t *)g_mem + off};
    t.d = (nvn_texdesc){.target = target, .format = NVN_FORMAT_RGBA8, .width = SIZE, .height = SIZE, .depth = 1, .levels = 1, .samples = 1};
    nvn_tex_layout(&t.d, &t.L);
    return t;
}
static uint8_t stored_red(const tex_t *t, unsigned layer) {   // the red of texel (3, 5) of level 0 of a layer, as the storage holds it
    uint8_t *linear = malloc((size_t)SIZE * SIZE * 4);
    CHECK("fixture deswizzle succeeds", !nvn_deswizzle(&t->d, 0, layer, t->mem, linear, SIZE * 4));
    uint8_t red = linear[(5 * SIZE + 3) * 4];
    free(linear);
    return red;
}
static void finish(void) { CHECK("submission completes", mtl_wait(mtl_sub_commit(), 5000000000ull)); CHECK("GPU has no error", !mtl_last_commit_error()); }
// SetRenderTargets with a full clear of each target, landed as a pass of its own (rp_flush): a clear-only pass whose targets are stored when it ends. layers[k] >= 0: target k is
// that layer of t, through a view
static void clear_pass(tex_t *t, int n, const int *layers, float red) {
    mtl_tex_gpu_written(t);
    memset(&R.rt, 0, sizeof R.rt); R.has_rt = 1; R.rt.n = n;
    for (int k = 0; k < n; k++) {
        R.rt.color[k] = t;
        if (layers && layers[k] >= 0) { R.rt.has_cview[k] = 1; R.rt.cview[k].set_layers = 1; R.rt.cview[k].min_layer = (uint16_t)layers[k]; R.rt.cview[k].nlayers = 1; }
        R.clear_c[k] = 1; R.cc[k] = MTLClearColorMake(red, 0, 0, 1);
    }
    rp_flush();
}
static void clear1(tex_t *t, float red) { clear_pass(t, 1, NULL, red); }

int main(void) {
    @autoreleasepool {
        mtl_init();
        if (posix_memalign(&g_mem, getpagesize(), POOL)) abort();
        memset(g_mem, 0, POOL);
        g_pool = (pool_t){.magic = MAGIC('P', 'O', 'O', 'L'), .mem = g_mem, .size = POOL, .flags = CACHED};
        mtl_pool_add(g_mem, POOL); nvn_dirty_add_range(g_mem, POOL);
        tex_t a = texture_at(7201, 0x10000, NVN_TEXTURE_TARGET_2D), b = texture_at(7202, 0x20000, NVN_TEXTURE_TARGET_2D), x = texture_at(7203, 0x40000, NVN_TEXTURE_TARGET_2D);
        tex_t cube = texture_at(7204, 0x60000, NVN_TEXTURE_TARGET_CUBEMAP);
        CHECK("fixture: the textures' storage does not overlap", a.L.size <= 0x10000 && b.L.size <= 0x20000 && x.L.size <= 0x20000 && cube.L.size <= 0x40000 && cube.L.layers == 6);
        uint64_t xa = (uint64_t)(uintptr_t)x.mem, aa = (uint64_t)(uintptr_t)a.mem;
        state_reset(); memset(&R, 0, sizeof R);

        // a run of passes: queued, landed together when the command buffer ends, each holding what its pass drew
        mtl_sub_begin();
        uint64_t q0 = g_gsbq_queued, b0 = g_gsbq_batches;
        clear1(&a, 0.2f);
        CHECK("a pass into a texture over storage the CPU can read queues its store", g_ngsbq == 1 && g_gsbq_queued == q0 + 1);
        clear1(&b, 0.4f);
        CHECK("the next pass's store joins it", g_ngsbq == 2 && g_gsbq_batches == b0);
        CHECK("its bookkeeping is made where the GPU wrote: the storage is held from uploads", gsb_held(a.mem, a.L.size) && gsb_held(b.mem, b.L.size));
        finish();
        CHECK("both stores land in one batch with the command buffer", g_ngsbq == 0 && g_gsbq_batches == b0 + 1);
        CHECK("each storage holds what its pass drew", stored_red(&a, 0) == 51 && stored_red(&b, 0) == 102);

        // the same target drawn again: one store, of the later content
        mtl_sub_begin();
        clear1(&a, 0.2f); clear1(&a, 0.6f);
        CHECK("a target drawn twice keeps one store queued", g_ngsbq == 1);
        finish();
        CHECK("which stores the later pass's content", stored_red(&a, 0) == 153);

        // six faces of a cube as six attachments of one pass, as Mario Kart 8 Deluxe draws its probes: one store of six images
        mtl_sub_begin();
        int faces[6] = {0, 1, 2, 3, 4, 5};
        clear_pass(&cube, 6, faces, 0.8f);
        CHECK("six faces drawn as six attachments are one store", g_ngsbq == 1 && g_gsbq[0].slice == 0 && g_gsbq[0].n == 6);
        finish();
        { int bad = 0; for (unsigned f = 0; f < 6; f++) bad += stored_red(&cube, f) != 204; CHECK("every face reaches its storage", !bad); }

        // a copy from the stored bytes lands the queue before it: it reads what the pass drew
        mtl_sub_begin();
        clear1(&a, 0.4f);
        CHECK("queued before the copy", g_ngsbq == 1);
        uint64_t e0 = g_gsbq_early;
        mtl_sub_copy(aa, xa, a.L.size);
        CHECK("a copy from the stored bytes lands the queue first", g_ngsbq == 0 && g_gsbq_early == e0 + 1);
        finish();
        CHECK("the copy reads what the pass drew", stored_red(&x, 0) == 102);

        // a fill over the stored bytes lands the queue before it: the fill is what the storage keeps
        mtl_sub_begin();
        clear1(&a, 0.6f);
        mtl_sub_fill(aa, a.L.size, 0x11111111u);
        CHECK("a fill over the stored bytes lands the queue first", g_ngsbq == 0);
        finish();
        CHECK("the fill, after the store, is what the storage holds", stored_red(&a, 0) == 0x11);

        // a fill elsewhere leaves the queue as it is; so does a fill while a pass that stores is open, away from its target
        mtl_sub_begin();
        clear1(&a, 0.2f);
        mtl_sub_fill(xa, x.L.size, 0);
        CHECK("a fill elsewhere keeps the queue", g_ngsbq == 1);
        finish();
        CHECK("and the store still lands", stored_red(&a, 0) == 51 && stored_red(&x, 0) == 0);

        // draws: one that reads the stored bytes as vertices lands the queue; one that reads other memory keeps it; the first of a pass that stores nothing lands it
        mtl_sub_begin();
        p_draw d = {NVN_DRAW_PRIMITIVE_TRIANGLES, 0, 3, 1};
        clear1(&a, 0.4f);
        memset(&R.rt, 0, sizeof R.rt); R.has_rt = 1; R.rt.n = 1; R.rt.color[0] = &b;   // the next pass stores too
        S.prog = NULL; S.vbuf[0].address = xa; S.vbuf[0].size = 64;
        gsbq_draw(&d, NULL);
        CHECK("a draw that reads other memory keeps the queue", g_ngsbq == 1);
        S.vbuf[0].address = aa + 256;
        gsbq_draw(&d, NULL);
        CHECK("a draw that reads the stored bytes as vertices lands it", g_ngsbq == 0);
        S.vbuf[0].address = xa;
        clear1(&a, 0.6f);
        p_draw_idx di = {NVN_DRAW_PRIMITIVE_TRIANGLES, 2, 0, 0, 0, 1, xa, aa + 64};   // indexed, indirect: indices elsewhere (to the pool's end, after the stored bytes), arguments in them
        memset(&R.rt, 0, sizeof R.rt); R.has_rt = 1; R.rt.n = 1; R.rt.color[0] = &b;
        gsbq_draw(NULL, &di);
        CHECK("an indirect draw whose arguments lie in the stored bytes lands it", g_ngsbq == 0);
        clear1(&a, 0.2f);
        memset(&R.rt, 0, sizeof R.rt); R.has_rt = 1;   // no colour target: the pass stores nothing
        gsbq_draw(&d, NULL);
        CHECK("the first draw of a pass that stores nothing lands it", g_ngsbq == 0);
        S.vbuf[0].address = 0; S.vbuf[0].size = 0; memset(&R, 0, sizeof R);
        finish();
        CHECK("the last store is what the storage holds", stored_red(&a, 0) == 51);

        // an op that may touch memory lands the queue before it (gsbq_op), and a pass that ends while it runs (pending clears it lands, say) is stored at once
        mtl_sub_begin();
        clear1(&b, 0.8f);
        gsbq_op(OP_COPY_T2T);
        CHECK("an op that may touch memory, with no pass open, lands the queue first", g_ngsbq == 0);
        uint64_t n0 = g_gsbq_now;
        g_exec_op = OP_COPY_T2T; clear1(&a, 0.4f); g_exec_op = OP_END;
        CHECK("a pass ending while such an op runs is stored at once", g_ngsbq == 0 && g_gsbq_now == n0 + 1);
        clear1(&b, 0.6f); gsbq_op(OP_SET_RT); gsbq_op(OP_BARRIER); gsbq_op(OP_BIND_TEX); gsbq_op(OP_DRAW); gsbq_op(OP_COPY_B2B);
        CHECK("targets, barriers, state, draws and buffer copies (checked in their own place) keep it", g_ngsbq == 1);
        g_exec_op = OP_SET_RT; clear1(&a, 0.2f); g_exec_op = OP_END;
        CHECK("a pass ending for new targets joins it", g_ngsbq == 2);
        finish();
        CHECK("and it lands with the command buffer", stored_red(&b, 0) == 153 && stored_red(&a, 0) == 51);

        nvn_dirty_remove_range(g_mem); mtl_pool_del(g_mem); mtl_drain();
    }
    printf("t_gsb_defer: %d checks, %d failed\n", checks, failed);
    return failed != 0;
}
