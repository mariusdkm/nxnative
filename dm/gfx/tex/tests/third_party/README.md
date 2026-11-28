Reference codecs used only by the unit tests (`t_bctc`); none of them goes into the host.

| Directory | What | Version | Licence |
|---|---|---|---|
| `bcdec/` | BC1–BC7 / BC6H decoder, the reference `t_bctc` checks `dm/gfx/msl/bctc.metal`'s decoders against bit for bit | 0.985 (iOrange/bcdec `80859ed`), unmodified | MIT or public domain (`bcdec/LICENSE`) |
| `stb_dxt/` | BC1 / BC3 / BC4 / BC5 encoder for the test images | stb_dxt.h v1.13 (nothings/stb `48fb1c9`), unmodified | MIT or public domain (end of the file) |
| `bc7enc/` | BC7 encoder for the test images | richgel999/bc7enc `f66c2e4`, `bc7enc.c` / `bc7enc.h`, unmodified | MIT or public domain (`bc7enc/LICENSE`) |
