# dm/gfx/tex — texture format mapping, block-linear deswizzling, BC transcoding

The part of the graphics layer that deals with texture data, called by the replay layer `../nvn/nvn_mtl.m`. It does three things:

1. converts NVN texture format numbers to Metal pixel formats;
2. unpacks the Switch's "block-linear" layout into an ordinary row-by-row layout;
3. transcodes BC textures into ETC2 / EAC / ASTC on GPUs that do not support BC compressed textures.

Block linear is how the Tegra X1 GPU stores textures: the data is not one row after another, but interleaved in small blocks of 64 bytes × 8 rows (GOBs), and several GOBs are then stacked into larger blocks according to a "block height" and a "block depth". The game's packaged texture files are in exactly this layout, and it must be undone before uploading to Metal.

## Files

| File | Contents |
|---|---|
| `nvn_fmt_mtl.h`, `nvn_fmt_mtl.c` | `nvn_fmt_to_mtl()`: NVN format (0x01–0x9C) → Metal pixel format + component remapping. Returns 1 for an exact match, 2 for a substitute (precision, bit order or interpretation differs and a conversion is needed), 0 when Metal has no corresponding format. How each format is handled is written in the comments inside the table. Pure C, no dependency on Metal headers |
| `nvn_deswizzle.h`, `nvn_deswizzle.c` | `nvn_deswizzle()`: deswizzles one level and one layer from block linear to linear; `nvn_swizzle()`: the reverse, used for round trips in unit tests; `nvn_bl_offset()`: the block-linear address of a single point. Pure C |
| `nvn_deswizzle_gpu.h`, `nvn_deswizzle_gpu.m` | A Metal compute shader version of the same deswizzling algorithm, used by the replay layer when uploading packaged textures; when initialization fails or an unsupported format is encountered, the replay layer falls back to the CPU version |
| `nvn_bctc.h`, `nvn_bctc.c` | BC transcoding on the CPU, and the Metal format and swizzle each BC format is stored in. Includes the transcoder `../msl/bctc.metal` as C |
| `nvn_bctc_gpu.h`, `nvn_bctc_gpu.m` | The same transcoder as a compute kernel, encoded by the replay layer into its upload batch and its command order |
| `../msl/bctc.metal` | The transcoder: BC decoders ported from bcdec, ETC2 / EAC / ASTC 4x4 encoders; C that also compiles as MSL. Its ASTC tables are written by `tests/bctc_tables.py` |
| `tests/` | Unit tests |

The offsets of each level and layer within the storage, and the block height and block depth actually used by each level, are all taken from `../nvn/nvn_tex.c` (`nvn_tex_layout`, `nvn_tex_level_offset`, `nvn_tex_level_tiles`); this directory only does addressing and moving within a level. Packaged parameters override the automatic block dimensions: [Packaged texture block dimensions and linear storage rows](../../../docs/reference/nvn-objects.md#packaged-texture-block-dimensions-and-linear-storage-rows).

## BC textures

A GPU without BC compressed textures (`supportsBCTextureCompression` of `MTLDevice` false) cannot create the game's BC textures, so each BC block is decoded and encoded again at upload into an ETC2, EAC or ASTC block, of the same size outside 3D textures, so memory does not grow. Which GPUs, the format each BC format is stored in, and how the replay layer reads and writes such textures: [GPUs without BC textures](../../../docs/reference/rendering.md#gpus-without-bc-textures). `nvn_fmt_set_bc(0)` switches the format map (`nvn_fmt_mtl.h`) to the transcoded formats.

Measured by `t_bctc` on an M1 Pro (its test images): PSNR against the BC decode BC1 37.4 / 40.9 dB (RGB / punch-through), BC2 / BC3 38.5 dB, BC4 / BC5 51.8 dB, BC7 43.4 dB, BC6H 56 dB (over x / (1 + x)); GPU 90 (BC7) to 220 (BC4) MB/s of BC input, 620 MB/s for BC6H; one CPU core 3.5 to 11 MB/s. A BC texture is never a render target and its raw blocks are not sampled through an uncompressed view (Metal has no such views; Breath of the Wild encodes one 32×32 BC4 texture on the GPU, GitHub issue #4, drawn through a shadow whose blocks are transcoded on their way back).

To tell it is on: `mtl_init` logs a `[RED] Metal device … has no BC texture formats` line. `DM_NO_BC=1` (read by `mtl_init`; any value but empty or `0`) makes any GPU take this path, to compare on a Mac; without it a GPU with BC formats stores BC textures as BC. It cannot be turned off on a GPU without BC formats, where it is the only way BC textures are created.

## Tests

```sh
make -C dm/gfx/tex/tests run       # run t_fmt_mtl, t_tex and t_bctc
```

- **`t_fmt_mtl`**: takes the mapping for every NVN format in 0x01–0x9C and, for every one whose mapping is not 0, actually creates a texture on the local Metal device; all of them must be created successfully. It also checks that every NVN format with sRGB in its name lands on a Metal sRGB format. It runs twice, with BC formats and without (`nvn_fmt_set_bc(0)`), the second time also creating each BC format's 3D mapping as a 3D texture. No game files needed.
- **`t_bctc`**: the BC transcoder against bcdec and the GPU's own decoders (`tests/third_party`: the reference codecs): decoders, transcoding quality on the CPU and the GPU, 3D textures, zero blocks and speed (groups A–D, listed at the top of `t_bctc.m`). Needs a Mac with BC, ETC2, EAC and ASTC HDR formats (Apple silicon); no game files.
- **`t_tex`**: the deswizzling tests, in several groups:

  | Group | Criterion |
  |---|---|
  | A round trip | Writes random data into each level and layer and reads it back out; must be byte-for-byte equal. Covers 2D, 2D array and 3D, several bytes-per-block values and non-power-of-two sizes |
  | B address formula | The result of `nvn_bl_offset()` equals the address computed by hand from the public layout rules |
  | D differential copies | Both copy directions match a byte-address oracle for 1,029 deterministic layouts, including padded pitches, byte tails, sparse mip tails, packaged block dimensions, arrays and cubes; untouched storage and row padding are compared too |
  | E hand-made 3D | Places markers at hand-computed addresses, checks where they land after deswizzling, and checks block height, block depth and storage size |

  The A round trip can only prove "one-to-one and within bounds"; it cannot prove that the layout formula is right. What backs it up is the hand-computed addresses of groups B and E, and the games that render right.

## Limitations

- `nvn_deswizzle()` does not support multisampled textures, textures with the LINEAR flag (which are linear to begin with) or the BUFFER target; it returns -1 when it encounters them.
- Cubes and cube arrays are handled as layered textures.
- The component bit order of the 16-bit packed formats (565 / 5551 / 4444) is mapped according to the format names and has not been checked with real data; they are marked as "substitute" in the format table.
