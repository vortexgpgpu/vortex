#!/usr/bin/env python3
"""Tile configuration and main loop of sgemmx, generated for one build.

Usage: gen_tile.py <-D flags...>  (the resolved VX_CFG_* flags, then the build's
CONFIGS, which override them); the header goes to stdout.

The header defines the CTA tiling (SGX_* macros), which the host and the kernel
share, and, for FP32, the main loop as one asm block with fixed registers: two
shared-memory stages of BK-deep K tiles filled through integer registers, 4x4
thread tiles fed by double-buffered fragments, accumulators returned in their
bank-assigned registers.

Under Zfinx the FP values live in x registers: the loop's 32 FP values (16
accumulators, two buffers of 4 + 4 fragments) take window 1 (x32-x63), the
addresses and copies window 0. Without register windows they do not fit next to
the integer registers, and the build takes the C++ pipeline.
"""
import re
import sys

D = {}
for a in sys.argv[1:]:
    for tok in a.split():
        m = re.match(r'-D(\w+)(?:=(\S+))?$', tok)
        if m:
            D[m.group(1)] = m.group(2) if m.group(2) is not None else '1'


def knob(name, default):
    v = D.get(name)
    if v is None:
        return default
    return int(v, 0)


def log2(x):
    return x.bit_length() - 1


def fail(msg):
    sys.stdout.write('#error "sgemmx: %s"\n' % msg)
    sys.exit(0)


XLEN = knob('VX_CFG_XLEN', 32)
NT = knob('VX_CFG_NUM_THREADS', 4)
NW = knob('VX_CFG_NUM_WARPS', 4)
LMEM_SIZE = knob('VX_CFG_LMEM_SIZE', 16384)
LMEM_BANKS = knob('VX_CFG_LMEM_NUM_BANKS', knob('VX_CFG_NUM_LSU_LANES', NT))
LSU_LANES = knob('VX_CFG_NUM_LSU_LANES', NT)
GPR_BANKS = knob('VX_CFG_NUM_GPR_BANKS', 4)
WIDE = knob('VX_CFG_EXT_LDST_WIDE_ENABLED', 1 if 'VX_CFG_EXT_LDST_WIDE_ENABLE' in D else 0)
RWIN = knob('VX_CFG_EXT_RWIN_ENABLED', 1 if 'VX_CFG_EXT_RWIN_ENABLE' in D else 0)
RVC = knob('VX_CFG_EXT_C_ENABLED', 1 if 'VX_CFG_EXT_C_ENABLE' in D else 0)
TYPE = D.get('TYPE', 'float')
ESIZE = 8 if TYPE == 'double' else 4

# Warp: an LM x LN lane grid (rows interleaved by ILV), each lane a 4x4 thread tile.
LM = 1 << (log2(NT) // 2)
LN = NT // LM
WTM, WTN = 4 * LM, 4 * LN

# CTA: WARPS warps, arranged for the squarest tile. With 32-thread warps, 8
# warps when they fit, as CUTLASS's two-stage SIMT SGEMM (Sm50 MmaPipelined:
# 64 x 64 x 8 CTA, 16 x 32 warp tiles). Else the most, from 4 up to 8, that
# leave room for a second CTA on the core (its work covers this one's barrier
# waits) and whose copies map onto the threads; else the most whose copies
# map; else the most that fit at all.
BK = knob('BK', 8)


def squarest(warps):
    wm_best, best = 1, None
    for wm in (1 << i for i in range(log2(warps) + 1)):
        bm, bn = wm * WTM, (warps // wm) * WTN
        score = (max(bm, bn) / min(bm, bn), -bm)
        if best is None or score < best:
            wm_best, best = wm, score
    return wm_best


def cta_lmem(warps):
    # two stages, at the widest padding
    wm = squarest(warps)
    return 2 * BK * (wm * WTM + (warps // wm) * WTN + 16) * ESIZE


def cta_copy_map(warps):
    wm = squarest(warps)
    t, bm, bn = warps * NT, wm * WTM, (warps // wm) * WTN
    return t % bm == 0 and t % BK == 0 and BK % (t // bm) == 0 and bn % (t // BK) == 0


def cta_warps():
    sizes = [1 << i for i in range(log2(min(NW, 8)), -1, -1)]
    if NT == 32 and NW >= 8 and cta_lmem(8) <= LMEM_SIZE and cta_copy_map(8):
        return 8
    for ctas in (2, 1):
        for w in sizes:
            if (ctas == 1 or w >= 4) and ctas * w <= NW and ctas * cta_lmem(w) <= LMEM_SIZE and cta_copy_map(w):
                return w
    return next((w for w in sizes if cta_lmem(w) <= LMEM_SIZE), 1)


WARPS = knob('WARPS', cta_warps())
WARPS_M = knob('WARPS_M', 1) if 'WARPS_M' in D else squarest(WARPS)
WARPS_N = WARPS // WARPS_M
T = WARPS * NT
BM, BN = WARPS_M * WTM, WARPS_N * WTN
if WARPS > NW or WARPS % WARPS_M:
    fail('WARPS=%d, WARPS_M=%d do not fit a core of %d warps' % (WARPS, WARPS_M, NW))

# FP32 main loop: fragments by vx_flw.q (16 B, so a lane's 4 rows or columns are
# adjacent), else by flw, a lane's rows LM apart so a warp's lanes read adjacent words
FAST_TYPE = TYPE == 'float' and knob('GEN', 1) != 0
LDSQ = WIDE and FAST_TYPE
AL, AE = (4, 1) if LDSQ else (1, LM)   # A row of (lane row r, element e) = r * AL + e * AE
BL, BE = (4, 1) if LDSQ else (1, LN)

# Global-to-shared copies, one K tile per thread per stage.
#  A (M x K): TPRA threads per tile row, each element c at k = ac + c * TPRA, so
#    the thread's loads and its transposed stores sit at constant offsets.
#  B (K x N): TPRB threads per k row, chunks of V elements (an XLEN-wide integer
#    move on a 64-bit core) TPRB * V apart.
TPRA = T // BM if T % BM == 0 else 0
TPRB = T // BK if T % BK == 0 else 0
EA = BM * BK // T if T else 0
EB = BN * BK // T if T else 0
V = 2 if (XLEN == 64 and ESIZE == 4 and EB % 2 == 0 and TPRB and BN % (2 * TPRB) == 0) else 1
copy_ok = bool(TPRA and TPRA <= BK and BK % TPRA == 0 and TPRB and BN % (TPRB * V) == 0
               and EA * T == BM * BK and EB * T == BN * BK)
FAST = FAST_TYPE and copy_ok


def lmem_passes(accesses, store):
    # passes the local memory takes for one request of (address, bytes) lanes: a
    # bank serves one word per pass, to one store lane, or to every read lane of
    # that word
    wb = XLEN // 8
    per_bank = {}
    for a, n in accesses:
        for w in range(a // wb, (a + n - 1) // wb + 1):
            per_bank.setdefault(w % LMEM_BANKS, set()).add((a, n) if store else w)
    return max(len(x) for x in per_bank.values())


def requests(lanes, store, slot_bytes=None):
    # a warp instruction's lmem passes: packets of LSU_LANES lanes, and a wide
    # access in XLEN-sized slots, one phase per slot
    total = 0
    for p0 in range(0, len(lanes), LSU_LANES):
        pk = lanes[p0:p0 + LSU_LANES]
        if slot_bytes is None:
            total += lmem_passes(pk, store)
        else:
            for s0 in range(0, pk[0][1], slot_bytes):
                total += lmem_passes([(a + s0, slot_bytes) for a, _ in pk], store)
    return total


def row_perm(swap):
    # bit swap of a row index: rows 2^i and 2^j trade places in each group
    if swap is None:
        return lambda r: r
    i, j = swap
    return lambda r: (r & ~((1 << i) | (1 << j))) | (((r >> i) & 1) << j) | (((r >> j) & 1) << i)


def lane_pos(lane, ilv):
    return (lane // (LN * ilv)) * ilv + lane % ilv, (lane % (LN * ilv)) // ilv


def a_passes(ilv, pa, swap):
    # lmem passes of A's share of one K tile of the CTA: copy stores, fragment loads
    perm = row_perm(swap)
    total = 0
    for warp in range(WARPS):
        wm = warp % WARPS_M
        if copy_ok:
            for c in range(EA):
                total += requests([(((t % TPRA + c * TPRA) * pa + perm(t // TPRA)) * ESIZE, ESIZE)
                                   for t in range(warp * NT, (warp + 1) * NT)], True)
        rows_ = [lane_pos(l, ilv)[0] for l in range(NT)]
        for k in range(BK):
            if LDSQ:
                total += requests([((k * pa + wm * WTM + r * 4) * 4, 16) for r in rows_], False, XLEN // 8)
            else:
                for e in range(4):
                    total += requests([((k * pa + wm * WTM + r * AL + e * AE) * ESIZE, ESIZE) for r in rows_], False)
    return total


def b_passes(ilv, pb):
    # B's share; B's offset in the stage shifts every lane alike, so it is left out
    total = 0
    for warp in range(WARPS):
        wn = warp // WARPS_M
        if copy_ok:
            for c in range(EB // V):
                total += requests([(((t // TPRB) * pb + (t % TPRB) * V + c * TPRB * V) * ESIZE, V * ESIZE)
                                   for t in range(warp * NT, (warp + 1) * NT)], True)
        cols = [lane_pos(l, ilv)[1] for l in range(NT)]
        for k in range(BK):
            if LDSQ:
                total += requests([((k * pb + wn * WTN + c * 4) * 4, 16) for c in cols], False, XLEN // 8)
            else:
                for e in range(4):
                    total += requests([((k * pb + wn * WTN + c * BL + e * BE) * ESIZE, ESIZE) for c in cols], False)
    return total


# The lane interleave, the row padding of each operand and A's copy-row order with
# the fewest lmem passes per K tile (then the least memory)
pad_step = 4 if LDSQ else (2 if V == 2 else 1)
ilvs = [knob('ILV', 1)] if 'ILV' in D else ([1, 2] if LM % 2 == 0 else [1])
pads = [knob('PAD', 4)] if 'PAD' in D else list(range(0, 9, pad_step))
rows = T // TPRA if copy_ok else 1
swaps = [None] + [(i, j) for i in range(log2(rows)) for j in range(i + 1, log2(rows))]
best = None
for ilv in ilvs:
    ka = min((a_passes(ilv, BM + p, s), p, i) for p in pads for i, s in enumerate(swaps))
    kb = min((b_passes(ilv, BN + p), p) for p in pads)
    key = (ka[0] + kb[0], ka[1] + kb[1], -ilv)
    if best is None or key < best[0]:
        best = (key, ilv, ka[1], kb[1], swaps[ka[2]])
_, ILV, PAD_A, PAD_B, AROW_SWAP = best
PA, PB = BM + PAD_A, BN + PAD_B      # stage row pitches (elements): A as [k][m], B as [k][n]
OFFB = BK * PA                       # B's offset in a stage
STAGE = BK * (PA + PB)               # elements per stage
LMEM_CTA = 2 * STAGE * ESIZE        # past the core's local memory, the launch fails

out = []
w = out.append
w('// generated by gen_tile.py: %s' % ' '.join(sys.argv[1:]))
w('// lmem passes per K tile of a CTA: %d' % best[0][0])
w('#define SGX_LM %d' % LM)
w('#define SGX_LN %d' % LN)
w('#define SGX_ILV %d' % ILV)
w('#define SGX_AL %d' % AL)
w('#define SGX_AE %d' % AE)
w('#define SGX_BL %d' % BL)
w('#define SGX_BE %d' % BE)
w('#define SGX_WARPS_M %d' % WARPS_M)
w('#define SGX_WARPS_N %d' % WARPS_N)
w('#define SGX_THREADS %d' % T)
w('#define SGX_BM %d' % BM)
w('#define SGX_BN %d' % BN)
w('#define SGX_BK %d' % BK)
w('#define SGX_PA %d' % PA)
w('#define SGX_PB %d' % PB)
w('#define SGX_STAGE %d' % STAGE)
w('#define SGX_LMEM_SIZE %d' % LMEM_CTA)
w('#define SGX_GEN %d' % (1 if FAST else 0))
if AROW_SWAP is None:
    w('#define SGX_AROW(r) (r)')
else:
    i, j = AROW_SWAP
    w('#define SGX_AROW(r) (((r) & ~%du) | ((((r) >> %d) & 1) << %d) | ((((r) >> %d) & 1) << %d))'
      % ((1 << i) | (1 << j), i, j, j, i))
w('#define SGX_COPY_MAP %d' % (1 if copy_ok else 0))
if copy_ok:
    w('#define SGX_TPRA %d' % TPRA)
    w('#define SGX_TPRB %d' % TPRB)
    w('#define SGX_V %d' % V)

if not FAST:
    print('\n'.join(out))
    sys.exit(0)


def no_gen(msg):
    # the main loop does not fit the registers: the C++ pipeline instead
    print('\n'.join(x.replace('SGX_GEN 1', 'SGX_GEN 0  // %s' % msg) for x in out))
    sys.exit(0)


if not RWIN:
    no_gen('Zfinx: the 32 FP values need register windows')

# --- FP registers: 16 accumulators and two buffers of 4 + 4 fragments, in
# window 1: FP register i is x(32 + i) ---
NB = 2
A_REG, B_REG, ACC_REG = {}, {}, {}


def match(pairs, slots, ok):
    # Kuhn's bipartite matching: pairs -> slots (each slot once), ok(pair, slot)
    own = {}

    def tryp(p, seen):
        for sl in slots:
            if sl in seen or not ok(p, sl):
                continue
            seen.add(sl)
            if sl not in own or tryp(own[sl], seen):
                own[sl] = p
                return True
        return False
    for p in pairs:
        if not tryp(p, set()):
            return None
    return {p: sl for sl, p in own.items()}


bank = lambda x: x % GPR_BANKS
if LDSQ:
    # fragment quads at aligned groups (vx_flw.q), accumulators in the other 16,
    # each in a bank apart from its two fragment sources in both buffers
    r = 32 - NB * 8
    for buf in range(NB):
        for m in range(4):
            A_REG[(buf, m)] = r
            r += 1
        for n in range(4):
            B_REG[(buf, n)] = r
            r += 1
    pairs = [(m, n) for m in range(4) for n in range(4)]
    slots = list(range(16))
    ok = lambda p, sl: all(bank(sl) != bank(A_REG[(b, p[0])]) and bank(sl) != bank(B_REG[(b, p[1])]) for b in range(NB))
    asg = match(pairs, slots, ok) or match(pairs, slots, lambda p, sl: True)
    for p, sl in asg.items():
        ACC_REG[p] = sl
else:
    # A fragments in banks 0/1, B in banks 2/3, each accumulator in the bank of
    # neither of its sources (with 4 banks)
    fpool = list(range(32))

    def take(b):
        for x in fpool:
            if b is None or bank(x) == b:
                fpool.remove(x)
                return x
        return fpool.pop(0)
    four = GPR_BANKS == 4
    for buf in range(NB):
        for m in range(4):
            A_REG[(buf, m)] = take(m % 2 if four else None)
        for n in range(4):
            B_REG[(buf, n)] = take(2 + n % 2 if four else None)
    for m in range(4):
        for n in range(4):
            ACC_REG[(m, n)] = take(((1 - m % 2) if n < 2 else (3 - n % 2)) if four else None)

XF = lambda r: 'x%d' % (32 + r)
ACC = lambda m, n: XF(ACC_REG[(m, n)])
FA = lambda buf, m: XF(A_REG[(buf, m)])
FB = lambda buf, n: XF(B_REG[(buf, n)])

# the windows (rd, rs1, rs2, rs3) an instruction needs: the FMAs read and write
# window 1, a fragment load writes window 1 from a window-0 address, the rest is
# window 0
W0, WFMA, WLD = (0, 0, 0, 0), (1, 1, 1, 1), (1, 0, 0, 0)

# --- integer registers ---
pool = ['s1', 's2', 's3', 's4', 's5', 's6', 's7', 's8', 's9', 's10', 's11', 'a0', 'a1', 'a2', 'a3', 'a4',
        'a5', 'a6', 'a7', 't0', 't1', 't2', 't3', 't4', 't5', 't6', 'ra']
P = ['fa', 'fb', 'sa', 'sb', 'ga', 'gb', 'btile', 'bar_id', 'bar_n', 'cnt']
used = []
budget = len(pool) - len(P)


def reg():
    if len(used) >= budget:
        no_gen('the main loop needs more than %d scratch registers' % budget)
    r = pool.pop(0)
    used.append(r)
    return r


def prm(name):
    return '%%[%s]' % name


code = []
emit = code.append
LD, ST = ('ld', 'sd') if V == 2 else ('lw', 'sw')
IMM_MAX = 2047

# fragment base registers per (stage, operand, k): (register, byte offset); a
# new base only where the 12-bit offset from the previous one runs out
frag_base = {}
for op, src, pitch in (('A', prm('fa'), PA), ('B', prm('fb'), PB)):
    r, boff = src, 0
    for st in range(2):
        for k in range(BK):
            off = (st * STAGE + k * pitch) * 4
            if off - boff + 12 * max(AE, BE) > IMM_MAX:
                r, boff = reg(), off
                emit('li %s, %d' % (r, boff))
                emit('add %s, %s, %s' % (r, r, src))
            frag_base[(st, op, k)] = (r, off - boff)

# store bases per stage: stage 1 through its own register when out of immediate reach
sts_off_a = [c * TPRA * PA * 4 for c in range(EA)]
sts_off_b = [c * TPRB * V * 4 for c in range(EB // V)]
sbase = {}
for op, src, offs in (('A', prm('sa'), sts_off_a), ('B', prm('sb'), sts_off_b)):
    sbase[(0, op)] = (src, 0)
    if STAGE * 4 + max(offs) <= IMM_MAX:
        sbase[(1, op)] = (src, STAGE * 4)
    else:
        r = reg()
        emit('li %s, %d' % (r, STAGE * 4))
        emit('add %s, %s, %s' % (r, r, src))
        sbase[(1, op)] = (r, 0)

# staging registers: the A elements and B chunks of one K tile
NSTAGE = EA + EB // V
if NSTAGE > budget - len(used):
    no_gen('%d staging registers do not fit' % NSTAGE)
r_sa = [reg() for _ in range(EA)]
r_sb = [reg() for _ in range(EB // V)]


def ldg(tile_off):
    # the K tile tile_off tiles past the A pointer, and the B pointer's tile
    ins = ['lw %s, %d(%s)' % (r, tile_off * BK * 4 + c * TPRA * 4, prm('ga')) for c, r in enumerate(r_sa)]
    ins += ['%s %s, %d(%s)' % (LD, r, c * TPRB * V * 4, prm('gb')) for c, r in enumerate(r_sb)]
    return ins


def sts(st):
    ra_, oa = sbase[(st, 'A')]
    rb_, ob = sbase[(st, 'B')]
    ins = ['sw %s, %d(%s)' % (r, oa + sts_off_a[c], ra_) for c, r in enumerate(r_sa)]
    ins += ['%s %s, %d(%s)' % (ST, r, ob + sts_off_b[c], rb_) for c, r in enumerate(r_sb)]
    return ins


def lds(buf, st, k):
    ra_, ia = frag_base[(st, 'A', k)]
    rb_, ib = frag_base[(st, 'B', k)]
    if LDSQ:
        # vx_flw.q: one 16 B load per fragment
        return [('.insn i 0x7b, 4, %s, %d(%s)' % (FA(buf, 0), ia, ra_), WLD),
                ('.insn i 0x7b, 4, %s, %d(%s)' % (FB(buf, 0), ib, rb_), WLD)]
    ins = [('lw %s, %d(%s)' % (FA(buf, e), ia + 4 * e * AE, ra_), WLD) for e in range(4)]
    ins += [('lw %s, %d(%s)' % (FB(buf, e), ib + 4 * e * BE, rb_), WLD) for e in range(4)]
    return ins


def mma(buf):
    return [('fmadd.s %s, %s, %s, %s, rne' % (ACC(m, n), FA(buf, m), FB(buf, n), ACC(m, n)), WFMA)
            for m in range(4) for n in range(4)]


def barrier():
    return '.insn r 0x0b, 4, 0, x0, %s, %s' % (prm('bar_id'), prm('bar_n'))


def interleave(fmas, others):
    # one other instruction after every second FMA (the first ones, the next
    # fragments, early); when there are more, spread evenly from the first FMA
    res, n, f = [], len(others), len(fmas)
    j = 0
    for i, x in enumerate(fmas):
        res.append(x)
        if 2 * n <= f:
            if i % 2 == 1 and j < n:
                res.append(others[j])
                j += 1
        else:
            while j < n and j * f <= i * n:
                res.append(others[j])
                j += 1
    return res + others[j:]


def spread(items, steps):
    # items over the given k steps, in order, as evenly as possible
    res = {s: [] for s in steps}
    if not steps:
        return res
    n = len(items)
    for i, x in enumerate(items):
        res[steps[i * len(steps) // n]].append(x)
    return res


def tile(half, last):
    # one K tile from stage `half`; the next tile's copies unless last
    st, nst = half, 1 - half
    copies_l, copies_s = {}, {}
    if not last:
        # the next tile's loads over the first half of the k steps, its stores
        # over the second half, all before the barrier at the last step
        loads = ['add %s, %s, %s' % (prm('gb'), prm('gb'), prm('btile'))] + ldg(half + 1)
        copies_l = spread(loads, list(range(0, max(1, BK // 2))))
        copies_s = spread(sts(nst), list(range(max(1, BK // 2), max(2, BK - 1))))
    for kk in range(BK):
        others = []
        if kk < BK - 1:
            others += lds((kk + 1) % 2, st, kk + 1)
        elif not last:
            emit(barrier())
            others += lds((kk + 1) % 2, nst, 0)
        others += copies_l.get(kk, []) + copies_s.get(kk, [])
        for x in interleave(mma(kk % 2), others):
            emit(x)


# zero the accumulators
for m in range(4):
    for n in range(4):
        emit(('li %s, 0' % ACC(m, n), WLD))
# prologue: tile 0 into stage 0, its first fragments
for x in ldg(0):
    emit(x)
for x in sts(0):
    emit(x)
emit(barrier())
for x in lds(0, 0, 0):
    emit(x)
# two K tiles per iteration, so each tile's stage is fixed; the last pair is
# peeled so that no tile past K is loaded
emit('beqz %s, 2f' % prm('cnt'))
emit('1:')
tile(0, False)
tile(1, False)
emit('addi %s, %s, %d' % (prm('ga'), prm('ga'), 2 * BK * 4))
emit('addi %s, %s, -1' % (prm('cnt'), prm('cnt')))
emit('bnez %s, 1b' % prm('cnt'))
emit('2:')
tile(0, False)
tile(1, True)



def win_op(funct7, w):
    # vx_rwin (funct7 1) or vx_rpfx (2): each field's window in that field, rs3's in funct3
    return ('.insn r 0x5B, %d, %d, x%d, x%d, x%d' % (w[3], funct7, w[0], w[1], w[2]), 'win')


def lower(items):
    # Window state for the instruction list. The FMAs, and any run of two or
    # more instructions needing the same windows, set them (vx_rwin); a lone
    # instruction between FMAs takes a prefix (vx_rpfx). Labels and branches are reached in window 0 and leave it, and
    # the block ends in window 0. Without C a window op fuses with the next
    # instruction only from the lower half of an 8-byte word: a prefix that
    # would sit in the upper half trades places with the FMA before it (the
    # FMAs touch only this step's registers, which no other instruction uses).
    items = [x if isinstance(x, tuple) else (x, W0) for x in items]
    res, cur = [], W0

    def put(x):
        res.append(x)

    def pos():
        return sum(1 for t, k in res if k != 'label')
    for i, (t, w) in enumerate(items):
        if t.endswith(':'):
            if cur != W0:
                put(win_op(1, W0))
                cur = W0
            put((t, 'label'))
            continue
        if t.split()[0] in ('beqz', 'bnez', 'j') and cur != W0:
            put(win_op(1, W0))
            cur = W0
        kind = 'fma' if w == WFMA else 'insn'
        if w == cur:
            put((t, kind))
            continue
        nxt = items[i + 1] if i + 1 < len(items) else None
        if w == WFMA or (nxt is not None and not nxt[0].endswith(':') and nxt[1] == w):
            put(win_op(1, w))
            cur = w
            put((t, kind))
            continue
        moved = None
        if not RVC and pos() % 2 == 1 and res and res[-1][1] == 'fma':
            moved = res.pop()
        put(win_op(2, w))
        put((t, kind))
        if moved is not None:
            put(moved)
    if cur != W0:
        put(win_op(1, W0))
    return [t for t, k in res]


code = lower(code)
# 4-byte instructions; without C, from an 8-byte boundary so the fusion pairs
# above line up
head = ['.option push', '.option norvc'] + ([] if RVC else ['.balign 8'])
code = head + code + ['.option pop']

acc_vars = ['c%d%d' % (m, n) for m in range(4) for n in range(4)]
clob = ['"%s"' % r for r in used] + ['"%s"' % XF(i) for i in range(32) if i not in ACC_REG.values()]
print('\n'.join(out))
print('#define SGX_MAINLOOP_INSTRS %d' % len([x for x in code if not x.endswith(':') and not x.startswith('.option') and not x.startswith('.balign')]))
print('#ifdef __VORTEX__')
print('struct sgx_params_t {')
print('  uintptr_t %s;' % ', '.join(P))
print('};')
print('static inline __attribute__((always_inline)) void sgx_mainloop(sgx_params_t& p, float (&acc)[4][4]) {')
for (m, n), r in sorted(ACC_REG.items()):
    print('  register float c%d%d __asm__("%s");' % (m, n, XF(r)))
print('  __asm__ volatile(')
for l in code:
    print('    "%s\\n\\t"' % l)
print('    : %s,' % ', '.join('[%s] "+r"(p.%s)' % (n, n) for n in P))
print('      %s' % ', '.join('"=r"(%s)' % v for v in acc_vars))
print('    :')
print('    : %s, "memory");' % ', '.join(clob))
for m in range(4):
    print('  ' + ' '.join('acc[%d][%d] = c%d%d;' % (m, n, m, n) for n in range(4)))
print('}')
print('#endif')
