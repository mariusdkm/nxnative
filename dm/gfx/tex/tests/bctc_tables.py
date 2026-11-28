#!/usr/bin/env python3
# Generates the tables of dm/gfx/msl/bctc.metal (the block between "BEGIN GENERATED" and "END GENERATED") from the procedures of the Khronos Data Format
# Specification 1.3, chapter 23 (ASTC): integer sequence encoding, colour and weight unquantization, partition pattern generation; and the BC7 (BPTC) partition
# tables, where each BC7 shape also gets the ASTC partition seed whose pattern differs from it at the fewest texels (labels permuted freely).
# Usage: bctc_tables.py (writes the block into bctc.metal). t_bctc checks the encoders' output on the GPU, which also checks these tables. See dm/gfx/tex/README.md, "BC textures".
import itertools, os, sys

OUT = []
def emit(s): OUT.append(s)

# ---- Integer sequence encoding (spec 23.12): decode procedures, inverted by enumeration
def trits_of(T):
    b = lambda lo, hi: (T >> lo) & ((1 << (hi - lo + 1)) - 1)
    if b(2, 4) == 7:
        C = (b(5, 7) << 2) | b(0, 1); t4 = t3 = 2
    else:
        C = b(0, 4)
        if b(5, 6) == 3: t4 = 2; t3 = (T >> 7) & 1
        else: t4 = (T >> 7) & 1; t3 = b(5, 6)
    c = lambda lo, hi: (C >> lo) & ((1 << (hi - lo + 1)) - 1)
    if c(0, 1) == 3:
        t2 = 2; t1 = (C >> 4) & 1; t0 = (((C >> 3) & 1) << 1) | (((C >> 2) & 1) & ~((C >> 3) & 1) & 1)
    elif c(2, 3) == 3:
        t2 = 2; t1 = 2; t0 = c(0, 1)
    else:
        t2 = (C >> 4) & 1; t1 = c(2, 3); t0 = (((C >> 1) & 1) << 1) | ((C & 1) & ~((C >> 1) & 1) & 1)
    return (t0, t1, t2, t3, t4)

def quints_of(Q):
    b = lambda lo, hi: (Q >> lo) & ((1 << (hi - lo + 1)) - 1)
    if b(1, 2) == 3 and b(5, 6) == 0:
        q0b = Q & 1
        q2 = (q0b << 2) | ((((Q >> 4) & 1) & ~q0b & 1) << 1) | (((Q >> 3) & 1) & ~q0b & 1); q1 = q0 = 4
    else:
        if b(1, 2) == 3:
            q2 = 4; C = (b(3, 4) << 3) | ((~b(5, 6) & 3) << 1) | (Q & 1)
        else:
            q2 = b(5, 6); C = b(0, 4)
        if (C & 7) == 5: q1 = 4; q0 = (C >> 3) & 3
        else: q1 = (C >> 3) & 3; q0 = C & 7
    return (q0, q1, q2)

trit_enc = [None] * 243
for T in range(256):
    t = trits_of(T); k = t[0] + 3 * t[1] + 9 * t[2] + 27 * t[3] + 81 * t[4]
    if trit_enc[k] is None: trit_enc[k] = T
quint_enc = [None] * 125
for Q in range(128):
    q = quints_of(Q); k = q[0] + 5 * q[1] + 25 * q[2]
    if quint_enc[k] is None: quint_enc[k] = Q
assert None not in trit_enc and None not in quint_enc

# ---- Ranges: (levels, trits, quints, bits) in ASTC's order (QUANT_2 .. QUANT_256)
RANGES = [(2,0,0,1),(3,1,0,0),(4,0,0,2),(5,0,1,0),(6,1,0,1),(8,0,0,3),(10,0,1,1),(12,1,0,2),(16,0,0,4),(20,0,1,2),(24,1,0,3),(32,0,0,5),
          (40,0,1,3),(48,1,0,4),(64,0,0,6),(80,0,1,4),(96,1,0,5),(128,0,0,7),(160,0,1,5),(192,1,0,6),(256,0,0,8)]

def rep(v, n, to):   # bit replication of an n-bit value to `to` bits
    r = 0; s = to
    while s > 0:
        s -= n
        r |= (v << s) if s >= 0 else (v >> -s)
    return r & ((1 << to) - 1)

def color_unq(levels, t, q, n, v):   # spec 23.13, Table 158; v is the ISE value (trit/quint * 2^n + bits)
    if not t and not q: return rep(v, n, 8)
    m = v & ((1 << n) - 1); D = v >> n
    a = m & 1; A = 0x1FF if a else 0
    bit = lambda i: (m >> i) & 1
    if t:
        C = {1: 204, 2: 93, 3: 44, 4: 22, 5: 11, 6: 5}[n]
        if n == 1: B = 0
        elif n == 2: b = bit(1); B = (b << 8) | (b << 4) | (b << 2) | (b << 1)                                   # b000b0bb0
        elif n == 3: c, b = bit(2), bit(1); B = (c << 8) | (b << 7) | (c << 3) | (b << 2) | (c << 1) | b       # cb000cbcb
        elif n == 4: d, c, b = bit(3), bit(2), bit(1); B = (d << 8) | (c << 7) | (b << 6) | (d << 2) | (c << 1) | b   # dcb000dcb
        elif n == 5: e, d, c, b = bit(4), bit(3), bit(2), bit(1); B = (e << 8) | (d << 7) | (c << 6) | (b << 5) | (e << 1) | d   # edcb000ed
        else: f, e, d, c, b = bit(5), bit(4), bit(3), bit(2), bit(1); B = (f << 8) | (e << 7) | (d << 6) | (c << 5) | (b << 4) | f   # fedcb000f
    else:
        C = {1: 113, 2: 54, 3: 26, 4: 13, 5: 6}[n]
        if n == 1: B = 0
        elif n == 2: b = bit(1); B = (b << 8) | (b << 3) | (b << 2)                                              # b0000bb00
        elif n == 3: c, b = bit(2), bit(1); B = (c << 8) | (b << 7) | (c << 2) | (b << 1) | c                   # cb0000cbc
        elif n == 4: d, c, b = bit(3), bit(2), bit(1); B = (d << 8) | (c << 7) | (b << 6) | (d << 1) | c          # dcb0000dc
        else: e, d, c, b = bit(4), bit(3), bit(2), bit(1); B = (e << 8) | (d << 7) | (c << 6) | (b << 5) | e      # edcb0000e
    u = D * C + B; u ^= A; return (A & 0x80) | (u >> 2)

def weight_unq(levels, t, q, n, v):   # spec 23.17, Tables 167 / 168, then 0..63 → 0..64
    if not t and not q: u = rep(v, n, 6)
    elif n == 0: u = {3: [0, 32, 63], 5: [0, 16, 32, 47, 63]}[levels][v]
    else:
        m = v & ((1 << n) - 1); D = v >> n; a = m & 1; A = 0x7F if a else 0; bit = lambda i: (m >> i) & 1
        if t:
            C = {1: 50, 2: 23, 3: 11}[n]
            if n == 1: B = 0
            elif n == 2: b = bit(1); B = (b << 6) | (b << 2) | b                                                   # b000b0b
            else: c, b = bit(2), bit(1); B = (c << 6) | (b << 5) | (c << 1) | b                                   # cb000cb
        else:
            C = {1: 28, 2: 13}[n]
            if n == 1: B = 0
            else: b = bit(1); B = (b << 6) | (b << 1)                                                                # b0000b0
        uu = D * C + B; uu ^= A; u = (A & 0x20) | (uu >> 2)
    return u + 1 if u > 32 else u

# Cross-checks against values fixed by the specification text
assert [weight_unq(6, 1, 0, 1, v) for v in range(6)] == [0, 64, 12, 52, 25, 39]
assert [weight_unq(8, 0, 0, 3, v) for v in range(8)] == [0, 9, 18, 27, 37, 46, 55, 64]

col_unq = [[color_unq(L, t, q, n, v) for v in range(L)] for (L, t, q, n) in RANGES[4:]]   # colour ranges start at QUANT_6
wgt_unq = [[weight_unq(L, t, q, n, v) for v in range(L)] for (L, t, q, n) in RANGES[:12]]
for u in col_unq: assert sorted(u)[0] == 0 and sorted(u)[-1] == 255 and len(set(u)) == len(u)
# nearest ISE value for each 8-bit colour value (ties to the lower unquantized value)
col_q = [[min(range(len(u)), key=lambda i: (abs(u[i] - x), u[i])) for x in range(256)] for u in col_unq]

# ---- Partition patterns (spec 23.21) for 4x4 blocks (small_block = 1)
def hash52(p):
    M = 0xFFFFFFFF
    p ^= p >> 15; p = (p - (p << 17)) & M; p = (p + (p << 7)) & M; p = (p + (p << 4)) & M
    p ^= p >> 5; p = (p + (p << 16)) & M; p ^= p >> 7; p ^= p >> 3
    p ^= (p << 6) & M; p ^= p >> 17
    return p

def select_partition(seed, x, y, z, pc, small):
    if small: x <<= 1; y <<= 1; z <<= 1
    seed += (pc - 1) * 1024
    r = hash52(seed)
    s = [((r >> sh) & 0xF) for sh in (0, 4, 8, 12, 16, 20, 24, 28, 18, 22, 26)] + [((r >> 30) | (r << 2)) & 0xF]
    s = [v * v for v in s]
    if seed & 1: sh1 = 4 if seed & 2 else 5; sh2 = 6 if pc == 3 else 5
    else: sh1 = 6 if pc == 3 else 5; sh2 = 4 if seed & 2 else 5
    sh3 = sh1 if seed & 0x10 else sh2
    sh = [sh1, sh2, sh1, sh2, sh1, sh2, sh1, sh2, sh3, sh3, sh3, sh3]
    s = [v >> k for v, k in zip(s, sh)]
    a = (s[0] * x + s[1] * y + s[10] * z + (r >> 14)) & 0x3F
    b = (s[2] * x + s[3] * y + s[11] * z + (r >> 10)) & 0x3F
    c = (s[4] * x + s[5] * y + s[8] * z + (r >> 6)) & 0x3F
    d = (s[6] * x + s[7] * y + s[9] * z + (r >> 2)) & 0x3F
    if pc < 4: d = 0
    if pc < 3: c = 0
    if a >= b and a >= c and a >= d: return 0
    if b >= c and b >= d: return 1
    if c >= d: return 2
    return 3

def astc_pattern(seed, pc): return [select_partition(seed, i % 4, i // 4, 0, pc, 1) for i in range(16)]

# BC7 shapes (texel i = y * 4 + x) and the anchor texels of subsets 1 and 2, from the BPTC specification
BC7_2 = [0xCCCC,0x8888,0xEEEE,0xECC8,0xC880,0xFEEC,0xFEC8,0xEC80,0xC800,0xFFEC,0xFE80,0xE800,0xFFE8,0xFF00,0xFFF0,0xF000,0xF710,0x008E,0x7100,0x08CE,0x008C,0x7310,0x3100,0x8CCE,
         0x088C,0x3110,0x6666,0x366C,0x17E8,0x0FF0,0x718E,0x399C,0xAAAA,0xF0F0,0x5A5A,0x33CC,0x3C3C,0x55AA,0x9696,0xA55A,0x73CE,0x13C8,0x324C,0x3BDC,0x6996,0xC33C,0x9966,0x0660,
         0x0272,0x04E4,0x4E40,0x2720,0xC936,0x936C,0x39C6,0x639C,0x9336,0x9CC6,0x817E,0xE718,0xCCF0,0x0FCC,0x7744,0xEE22]
BC7_3 = [0xAA685050,0x6A5A5040,0x5A5A4200,0x5450A0A8,0xA5A50000,0xA0A05050,0x5555A0A0,0x5A5A5050,0xAA550000,0xAA555500,0xAAAA5500,0x90909090,0x94949494,0xA4A4A4A4,0xA9A59450,0x2A0A4250,
         0xA5945040,0x0A425054,0xA5A5A500,0x55A0A0A0,0xA8A85454,0x6A6A4040,0xA4A45000,0x1A1A0500,0x0050A4A4,0xAAA59090,0x14696914,0x69691400,0xA08585A0,0xAA821414,0x50A4A450,0x6A5A0200,
         0xA9A58000,0x5090A0A8,0xA8A09050,0x24242424,0x00AA5500,0x24924924,0x24499224,0x50A50A50,0x500AA550,0xAAAA4444,0x66660000,0xA5A0A5A0,0x50A050A0,0x69286928,0x44AAAA44,0x66666600,
         0xAA444444,0x54A854A8,0x95809580,0x96969600,0xA85454A8,0x80959580,0xAA141414,0x96960000,0xAAAA1414,0xA05050A0,0xA0A5A5A0,0x96000000,0x40804080,0xA9A8A9A8,0xAAAAAA44,0x2A4A5254]
BC7_A2 = [15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,2,8,2,2,8,8,15,2,8,2,2,8,8,2,2,15,15,6,8,2,8,15,15,2,8,2,2,2,15,15,6,6,2,6,8,15,15,2,2,15,15,15,15,15,2,2,15]
BC7_A3A = [3,3,15,15,8,3,15,15,8,8,6,6,6,5,3,3,3,3,8,15,3,3,6,10,5,8,8,6,8,5,15,15,8,15,3,5,6,10,8,15,15,3,15,5,15,15,15,15,3,15,5,5,5,8,5,10,5,10,8,13,15,12,3,3]
BC7_A3B = [15,8,8,3,15,15,3,8,15,15,15,15,15,15,15,8,15,8,15,3,15,8,15,8,3,15,6,10,15,15,10,8,15,3,15,10,10,8,9,10,6,15,8,15,3,6,6,8,15,3,15,15,15,15,15,15,15,15,15,15,3,15,15,8]
bc7_2 = [[(m >> i) & 1 for i in range(16)] for m in BC7_2]
bc7_3 = [[(m >> (2 * i)) & 3 for i in range(16)] for m in BC7_3]

pat2 = {s: astc_pattern(s, 2) for s in range(1024)}
pat3 = {s: astc_pattern(s, 3) for s in range(1024)}
def best(target, pats, k):
    bestv = None
    for s, p in pats.items():
        if len(set(p)) < k: continue
        for perm in itertools.permutations(range(k)):
            e = sum(perm[p[i]] != target[i] for i in range(16))
            if bestv is None or e < bestv[0]: bestv = (e, s, p)   # the pattern as the decoder numbers it: the endpoints are packed in that order
    return bestv
map2 = [best(t, pat2, 2) for t in bc7_2]
map3 = [best(t, pat3, 3) for t in bc7_3]
print('// %d of 64 two-subset and %d of 64 three-subset BC7 shapes have an exact ASTC pattern' % (sum(m[0] == 0 for m in map2), sum(m[0] == 0 for m in map3)), file=sys.stderr)

def pmask(p): return sum(v << (2 * i) for i, v in enumerate(p))
def arr(name, ctype, vals, per=24, fmt='%d'):
    out = ['BCONST %s %s[%d] = {' % (ctype, name, len(vals))]
    for i in range(0, len(vals), per): out.append('    ' + ', '.join(fmt % v for v in vals[i:i + per]) + ',')
    out.append('};')
    return '\n'.join(out)

emit('// BEGIN GENERATED by dm/gfx/tex/tests/bctc_tables.py: do not edit by hand')
emit(arr('k_astc_trit_enc', 'uint8_t', trit_enc))
emit(arr('k_astc_quint_enc', 'uint8_t', quint_enc))
emit('// colour ranges in ASTC order (QUANT_2 .. QUANT_256): levels, trits, quints, bits; offsets of each range in the flat tables')
emit(arr('k_astc_range', 'uint16_t', [v for r in RANGES for v in r], per=28))
offs = []; o = 0
for (L, _, _, _) in RANGES[4:]: offs.append(o); o += L
emit('// colour tables start at QUANT_6 (k_astc_col_off[q - 4])')
emit(arr('k_astc_col_off', 'uint16_t', offs + [o], per=22))
emit(arr('k_astc_col_unq', 'uint8_t', [v for u in col_unq for v in u]))
emit('// k_astc_col_q[(q - 4) * 256 + x]: the ISE value nearest to the 8-bit value x')
emit(arr('k_astc_col_q', 'uint8_t', [v for q in col_q for v in q]))
woffs = []; o = 0
for (L, _, _, _) in RANGES[:12]: woffs.append(o); o += L
emit(arr('k_astc_wgt_off', 'uint16_t', woffs + [o], per=22))
emit(arr('k_astc_wgt_unq', 'uint8_t', [v for u in wgt_unq for v in u]))
emit('// k_astc_wgt_q[q * 65 + u]: the ISE value of weight range q nearest to the weight u (0..64)')
emit(arr('k_astc_wgt_q', 'uint8_t', [min(range(len(u)), key=lambda i: (abs(u[i] - x), u[i])) for u in wgt_unq for x in range(65)], per=26))
emit('// BC7 shape → the ASTC 2- / 3-partition seed nearest to it and that seed\'s pattern as ASTC numbers its partitions (2 bits per texel, texel i = y * 4 + x)')
emit(arr('k_bc7_astc2_seed', 'uint16_t', [m[1] for m in map2], per=16))
emit(arr('k_bc7_astc2_pat', 'uint32_t', [pmask(m[2]) for m in map2], per=8, fmt='0x%08x'))
emit(arr('k_bc7_astc3_seed', 'uint16_t', [m[1] for m in map3], per=16))
emit(arr('k_bc7_astc3_pat', 'uint32_t', [pmask(m[2]) for m in map3], per=8, fmt='0x%08x'))
emit('// BC7 / BPTC partition shapes: 2 subsets one bit per texel, 3 subsets two bits per texel (texel i = y * 4 + x), and the anchor texels of subsets 1 and 2 (BC6H uses')
emit('// the first 32 two-subset shapes)')
emit(arr('k_bc7_p2', 'uint16_t', BC7_2, per=16, fmt='0x%04x'))
emit(arr('k_bc7_p3', 'uint32_t', BC7_3, per=8, fmt='0x%08x'))
emit(arr('k_bc7_a2', 'uint8_t', BC7_A2, per=32))
emit(arr('k_bc7_a3a', 'uint8_t', BC7_A3A, per=32))
emit(arr('k_bc7_a3b', 'uint8_t', BC7_A3B, per=32))
emit('// END GENERATED')

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'msl', 'bctc.metal')
src = open(path).read()
a, b = src.index('// BEGIN GENERATED'), src.index('// END GENERATED') + len('// END GENERATED')
new = src[:a] + '\n'.join(OUT) + src[b:]
if new != src:
    with open(path, 'w') as f: f.write(new)
print('bctc_tables.py: %s' % ('updated ' + path if new != src else 'unchanged'), file=sys.stderr)
