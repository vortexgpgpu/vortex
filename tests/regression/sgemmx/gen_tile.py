#!/usr/bin/env python3
"""Tile configuration and main loop of sgemmx, generated for one build.

Usage: gen_tile.py <-D flags...>  (the resolved VX_CFG_* flags, then the build's
CONFIGS, which override them); the header goes to stdout.

The header defines the CTA tiling (SGX_* macros), which the host and the kernel
share, and, for FP32, the main loop as one asm block with fixed registers: two
shared-memory stages of BK-deep K tiles filled through integer registers, 4x4
thread tiles fed by double-buffered fragments, accumulators returned in their
bank-assigned registers.

Under Zfinx the FP values live in x registers: the loop's FP values (16
accumulators and the fragments) take window 1 (x32-x63), with the fragment
bases when they fit there, and the copies window 0. Without register windows
they do not fit next to the integer registers, and the build takes the C++
pipeline.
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
# The generated loop keeps its FP values in window 1 (x32-x63): without register
# windows (32 registers) the build takes the C++ pipeline.
RWIN = knob('VX_CFG_NUM_RV_REGS', 64) > 32
FAST_TYPE = TYPE == 'float' and knob('GEN', 1) != 0 and RWIN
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


# --- FP registers: 16 accumulators and two buffers of 4 + 4 fragments, in
# window 1: FP register i is x(32 + i). With single fragment loads, one buffer
# of A: the FMAs go row by row, so A's row m for the next k step loads as soon
# as the FMAs of row m are issued, and B's double buffer covers the rest. The
# 4 registers this frees hold the fragment bases, so that the fragment loads
# take the FMAs' windows. ---
NB = 2
FREE1 = []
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
            A_REG[(buf, m)] = take(m % 2 if four else None) if buf == 0 else A_REG[(0, m)]
        for n in range(4):
            B_REG[(buf, n)] = take(2 + n % 2 if four else None)
    for m in range(4):
        for n in range(4):
            ACC_REG[(m, n)] = take(((1 - m % 2) if n < 2 else (3 - n % 2)) if four else None)
    FREE1 = fpool

XF = lambda r: 'x%d' % (32 + r)
ACC = lambda m, n: XF(ACC_REG[(m, n)])
FA = lambda buf, m: XF(A_REG[(buf, m)])
FB = lambda buf, n: XF(B_REG[(buf, n)])

# the windows (rd, rs1, rs2, rs3) an instruction needs, None where it does not
# name the field: the FMAs read and write window 1, a fragment load writes
# window 1 from a window-0 address, the rest is window 0
W0, WFMA = (0, 0, 0, 0), (1, 1, 1, 1)
WI = (0, 0, None, None)        # load, or register-immediate op, in window 0
WR = (0, 0, 0, None)           # register-register op in window 0
WST = (None, 0, 0, None)       # store from window 0


def meet(a, b):
    # windows that satisfy both, or None
    r = []
    for x, y in zip(a, b):
        if x is not None and y is not None and x != y:
            return None
        r.append(y if x is None else x)
    return tuple(r)


def fits(cur, w):
    return meet(cur, w) is not None


class Ins:
    # one instruction of the block: its text, windows, the registers it writes
    # (d) and reads (u), and its memory access: ('ld' | 'st', region), or
    # 'fence' for what nothing moves across (barriers, labels, branches)
    __slots__ = ('t', 'w', 'd', 'u', 'm')

    def __init__(self, t, w=WR, d=(), u=(), m=None):
        self.t, self.w, self.d, self.u, self.m = t, w, set(d), set(u), m


def indep(a, b):
    # a and b may trade places: no register dependence, no store against an
    # access to its region, neither a fence
    if a.m == 'fence' or b.m == 'fence':
        return False
    if a.d & (b.d | b.u) or b.d & a.u:
        return False
    return not (a.m and b.m and a.m[1] == b.m[1] and 'st' in (a.m[0], b.m[0]))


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
# new base only where the 12-bit offset from the previous one runs out. The
# bases go to window 1 when it has room for them all, else window 0 (FBW); a
# fragment load writes window 1 from its base's window (WLD)
plan, frag_at = [], {}
for op, src, pitch in (('A', prm('fa'), PA), ('B', prm('fb'), PB)):
    plan.append((src, 0))
    for st in range(2):
        for k in range(BK):
            off = (st * STAGE + k * pitch) * 4
            if off - plan[-1][1] + 12 * max(AE, BE) > IMM_MAX:
                plan.append((src, off))
            frag_at[(st, op, k)] = (len(plan) - 1, off - plan[-1][1])
FBW = 1 if len(plan) <= len(FREE1) else 0
base_reg = []
for i, (src, boff) in enumerate(plan):
    if FBW:
        # spelled out, as li expands to forms that name x0 or rd as a source
        r = XF(FREE1[i])
        if boff <= IMM_MAX:
            emit(Ins('addi %s, %s, %d' % (r, src, boff), (1, 0, None, None), d=[r], u=[src]))
        else:
            hi = (boff + 0x800) >> 12
            emit(Ins('lui %s, %d' % (r, hi), (1, None, None, None), d=[r]))
            emit(Ins('addi %s, %s, %d' % (r, r, boff - (hi << 12)), (1, 1, None, None), d=[r], u=[r]))
            emit(Ins('add %s, %s, %s' % (r, r, src), (1, 1, 0, None), d=[r], u=[r, src]))
    elif boff:
        r = reg()
        emit(Ins('li %s, %d' % (r, boff), WI, d=[r]))
        emit(Ins('add %s, %s, %s' % (r, r, src), d=[r], u=[r, src]))
    else:
        r = src
    base_reg.append(r)
frag_base = {key: (base_reg[i], o) for key, (i, o) in frag_at.items()}
WLD = (1, FBW, None, None)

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
        emit(Ins('li %s, %d' % (r, STAGE * 4), WI, d=[r]))
        emit(Ins('add %s, %s, %s' % (r, r, src), d=[r], u=[r, src]))
        sbase[(1, op)] = (r, 0)

# staging registers: the A elements and B chunks of one K tile. With 3 or more
# k steps ahead of the barrier, A and B take turns in one set (A's loads, A's
# stores, then B's loads and stores), which leaves the compiler more registers
# for what lives across the loop
SHARED = BK - 1 >= 3
NSTAGE = max(EA, EB // V) if SHARED else EA + EB // V
if NSTAGE > budget - len(used):
    no_gen('%d staging registers do not fit' % NSTAGE)
r_stage = [reg() for _ in range(NSTAGE)]
r_sa = r_stage[:EA]
r_sb = r_stage[:EB // V] if SHARED else r_stage[EA:]


def ldg(tile_off, ops='AB'):
    # the K tile tile_off tiles past the A pointer, and the B pointer's tile
    ga, gb = prm('ga'), prm('gb')
    ins = [Ins('lw %s, %d(%s)' % (r, tile_off * BK * 4 + c * TPRA * 4, ga), WI, d=[r], u=[ga], m=('ld', 'global'))
           for c, r in enumerate(r_sa) if 'A' in ops]
    ins += [Ins('%s %s, %d(%s)' % (LD, r, c * TPRB * V * 4, gb), WI, d=[r], u=[gb], m=('ld', 'global'))
            for c, r in enumerate(r_sb) if 'B' in ops]
    return ins


def sts(st, ops='AB'):
    ra_, oa = sbase[(st, 'A')]
    rb_, ob = sbase[(st, 'B')]
    reg_ = ('st', 'lmem%d' % st)
    ins = [Ins('sw %s, %d(%s)' % (r, oa + sts_off_a[c], ra_), WST, u=[r, ra_], m=reg_)
           for c, r in enumerate(r_sa) if 'A' in ops]
    ins += [Ins('%s %s, %d(%s)' % (ST, r, ob + sts_off_b[c], rb_), WST, u=[r, rb_], m=reg_)
            for c, r in enumerate(r_sb) if 'B' in ops]
    return ins


def lds(buf, st, k):
    ra_, ia = frag_base[(st, 'A', k)]
    rb_, ib = frag_base[(st, 'B', k)]
    reg_ = ('ld', 'lmem%d' % st)
    if LDSQ:
        # vx_flw.q: one 16 B load per fragment
        return [Ins('.insn i 0x7b, 4, %s, %d(%s)' % (FA(buf, 0), ia, ra_), WLD,
                    d=[FA(buf, e) for e in range(4)], u=[ra_], m=reg_),
                Ins('.insn i 0x7b, 4, %s, %d(%s)' % (FB(buf, 0), ib, rb_), WLD,
                    d=[FB(buf, e) for e in range(4)], u=[rb_], m=reg_)]
    ins = [Ins('lw %s, %d(%s)' % (FA(buf, e), ia + 4 * e * AE, ra_), WLD, d=[FA(buf, e)], u=[ra_], m=reg_)
           for e in range(4)]
    ins += [Ins('lw %s, %d(%s)' % (FB(buf, e), ib + 4 * e * BE, rb_), WLD, d=[FB(buf, e)], u=[rb_], m=reg_)
            for e in range(4)]
    return ins


def mma(buf):
    return [Ins('fmadd.s %s, %s, %s, %s, rne' % (ACC(m, n), FA(buf, m), FB(buf, n), ACC(m, n)), WFMA,
                d=[ACC(m, n)], u=[ACC(m, n), FA(buf, m), FB(buf, n)])
            for m in range(4) for n in range(4)]


def barrier():
    return Ins('.insn r 0x0b, 4, 0, x0, %s, %s' % (prm('bar_id'), prm('bar_n')),
               W0, u=[prm('bar_id'), prm('bar_n')], m='fence')


def fence(t):
    # a label or a branch
    return Ins(t, W0, m='fence')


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
    bump = Ins('add %s, %s, %s' % (prm('gb'), prm('gb'), prm('btile')), d=[prm('gb')], u=[prm('gb'), prm('btile')])
    if not last and SHARED:
        # the k steps ahead of the barrier in three parts: A's loads, then A's
        # stores and B's loads, then B's stores
        ks = list(range(BK - 1))
        q = len(ks) // 3
        copies_l = spread(ldg(half + 1, 'A'), ks[:q])
        copies_s = spread(sts(nst, 'A'), ks[q:2 * q])
        for kk, xs in spread([bump] + ldg(half + 1, 'B'), ks[q:2 * q]).items():
            copies_s[kk] += xs
        copies_s.update({kk: xs for kk, xs in spread(sts(nst, 'B'), ks[2 * q:]).items()})
    elif not last:
        # the next tile's loads over the first half of the k steps, its stores
        # over the second half, all before the barrier at the last step
        loads = [bump] + ldg(half + 1)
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
        code.extend(interleave(mma(kk % 2), others))


# copies per group: pairs spread over the step beat longer runs, whose
# fewer window writes do not make up for the bunched loads
COPY_GROUP = 2


def interleave(fmas, others):
    # The fragment loads spread evenly over the FMAs (one after every second
    # FMA while there are few enough), and the copies, in groups that one set
    # of windows serves, spread over the step on their own. Each goes no
    # earlier than after the last FMA it must follow: a fragment load after
    # the FMAs that read the register it reloads.
    frag, copies, gw = [], [], None
    for x in others:
        if x.m == ('ld', 'global') or (x.m and x.m[0] == 'st') or x.w == WR:
            if copies and fits(gw, x.w) and len(copies[-1]) < COPY_GROUP:
                copies[-1].append(x)
                gw = meet(gw, x.w)
            else:
                copies.append([x])
                gw = x.w
        else:
            frag.append([x])

    def legal(xs):
        return max([i for i, y in enumerate(fmas) for x in xs if not indep(x, y)], default=-1)
    # the fragment loads free to go anywhere first, then those that follow FMAs
    frag.sort(key=lambda u: legal(u) >= 0)
    f, nf, nc = len(fmas), len(frag), len(copies)
    units = [(max((2 * j + 1) if 2 * nf <= f else (j * f) // nf, legal(u)), u) for j, u in enumerate(frag)]
    units += [(max(((2 * j + 1) * f) // (2 * nc), legal(u)), u) for j, u in enumerate(copies)]
    units.sort(key=lambda su: su[0])
    res, k = [], 0
    for i, x in enumerate(fmas):
        res.append(x)
        while k < len(units) and units[k][0] <= i:
            res.extend(units[k][1])
            k += 1
    for _, u in units[k:]:
        res.extend(u)
    return res


# zero the accumulators
for m in range(4):
    for n in range(4):
        emit(Ins('li %s, 0' % ACC(m, n), (1, 0, None, None), d=[ACC(m, n)]))
# prologue: tile 0 into stage 0, its first fragments
for ops in ('A', 'B'):
    code.extend(ldg(0, ops))
    code.extend(sts(0, ops))
emit(barrier())
code.extend(lds(0, 0, 0))
# two K tiles per iteration, so each tile's stage is fixed; the last pair is
# peeled so that no tile past K is loaded
emit(fence('beqz %s, 2f' % prm('cnt')))
emit(fence('1:'))
tile(0, False)
tile(1, False)
emit(Ins('addi %s, %s, %d' % (prm('ga'), prm('ga'), 2 * BK * 4), WI, d=[prm('ga')], u=[prm('ga')]))
emit(Ins('addi %s, %s, -1' % (prm('cnt'), prm('cnt')), WI, d=[prm('cnt')], u=[prm('cnt')]))
emit(fence('bnez %s, 1b' % prm('cnt')))
emit(fence('2:'))
tile(0, False)
tile(1, True)


def win_op(funct7, w):
    # vx_rwin (funct7 1) or vx_rpfx (2): each field's window in that field, rs3's in funct3
    return '.insn r 0x5B, %d, %d, x%d, x%d, x%d' % (w[3], funct7, w[0], w[1], w[2])


def lower(items, order):
    # Window state for the instruction list. A run of instructions needing the
    # same windows sets them once (vx_rwin); a lone instruction between two of
    # the current windows takes a prefix (vx_rpfx). Labels and branches are
    # reached in window 0 and leave it, and the block ends in window 0.
    # Without C a window op fuses with the next instruction only from the lower
    # half of an 8-byte word. A window op that would sit in the upper half is
    # moved down by one word where the dependences allow: a vx_rpfx trades
    # places with the instruction before it; ahead of a vx_rwin, the run that
    # ends takes the next instruction of its windows from further on (pull), or
    # gives its last instruction to the next run of its windows (push), trying
    # them in the given order; else that last instruction follows the next
    # run's first under a prefix (one word more). Else the op is left unfused,
    # which costs a front-end step and nothing else.
    rest = list(items)
    res = []          # (text, kind): kind 'win', 'label', 'insn' (sticky) or 'pfx' (prefixed)
    st = {'cur': W0, 'pos': 0, 'run': 0}

    def put(t, kind):
        res.append((t, kind))
        if kind != 'label':
            st['pos'] += 1

    def hard(x):
        return x.m == 'fence'

    def odd():
        return not RVC and st['pos'] % 2 == 1

    def pull():
        # the next instruction of the current windows that may move up to here
        cur = st['cur']
        for j, y in enumerate(rest):
            if hard(y):
                return False
            if fits(cur, y.w) and all(indep(y, z) for z in rest[:j]):
                del rest[j]
                put(y.t, 'insn')
                last.append(y)
                st['run'] += 1
                return True
        return False

    def push():
        # the run's last instruction, down to the next run of its windows
        if st['run'] < 2 or res[-1][1] != 'insn':
            return False
        p = last[-1]
        for j, y in enumerate(rest):
            if hard(y):
                return False
            if j > 0 and fits(y.w, p.w):
                if all(indep(p, z) for z in rest[:j]):
                    rest.insert(j, p)
                    res.pop()
                    last.pop()
                    st['pos'] -= 1
                    st['run'] -= 1
                    return True
                return False
        return False

    def concrete(w):
        return tuple(0 if v is None else v for v in w)

    def run_win():
        # the windows of the run from rest[0]: those of the longest stretch
        # that one set of windows serves, 0 in the fields no one names
        c = rest[0].w
        for y in rest[1:]:
            if hard(y) or meet(c, y.w) is None:
                break
            c = meet(c, y.w)
        return concrete(c)

    def sink():
        # the run's last instruction behind the next run's first, under a prefix
        x = rest[0] if rest else None
        if st['run'] < 2 or res[-1][1] != 'insn' or x is None or hard(x) or not indep(last[-1], x):
            return False
        res.pop()
        p = last.pop()
        st['pos'] -= 1
        w = run_win()
        rest.pop(0)
        put(win_op(1, w), 'win')
        put(x.t, 'insn')
        last.append(x)
        put(win_op(2, st['cur']), 'win')
        put(p.t, 'pfx')
        st['cur'], st['run'] = w, 1
        return True

    def set_win(w=None):
        if odd() and st['run'] > 0:
            fix = {'pull': pull, 'push': push}
            if not any(fix[f]() for f in order) and w is None and sink():
                return
        w = w or run_win()
        put(win_op(1, w), 'win')
        st['cur'], st['run'] = w, 0

    last = []         # the Ins of the 'insn' entries of res, in order
    while rest:
        x = rest[0]
        if x.t.endswith(':'):
            rest.pop(0)
            if st['cur'] != W0:
                set_win(W0)
            put(x.t, 'label')
            st['run'] = 0
            continue
        if hard(x) and st['cur'] != W0:
            set_win(W0)
        if not fits(st['cur'], x.w):
            nxt = rest[1] if len(rest) > 1 else None
            if nxt is not None and not hard(nxt) and fits(st['cur'], nxt.w):
                # a lone instruction: a prefix
                rest.pop(0)
                if odd() and res and res[-1][1] == 'insn' and indep(last[-1], x):
                    t, _ = res.pop()
                    p = last.pop()
                    st['pos'] -= 1
                    put(win_op(2, concrete(x.w)), 'win')
                    put(x.t, 'pfx')
                    put(t, 'insn')
                    last.append(p)
                else:
                    put(win_op(2, concrete(x.w)), 'win')
                    put(x.t, 'pfx')
                continue
            set_win()
            continue    # x is still first: pull() may have taken another before it
        rest.pop(0)
        put(x.t, 'insn')
        last.append(x)
        st['run'] += 1
    if st['cur'] != W0:
        set_win(W0)
    return [t for t, k in res]


def unfused(block):
    # window ops in the upper half of their 8-byte word
    pos, n = 0, 0
    for t in block:
        if t.endswith(':'):
            continue
        n += pos % 2 == 1 and t.startswith('.insn r 0x5B')
        pos += 1
    return 0 if RVC else n


# the lowering with the fewest unfused window ops, then the fewest words
code = min((lower(code, o) for o in (('pull', 'push'), ('push', 'pull'))),
           key=lambda b: (unfused(b), len([t for t in b if not t.endswith(':')])))
# 4-byte instructions; without C, from an 8-byte boundary so the fusion pairs
# above line up
head = ['.option push', '.option norvc'] + ([] if RVC else ['.balign 8'])
code = head + code + ['.option pop']

acc_vars = ['c%d%d' % (m, n) for m in range(4) for n in range(4)]
# every window-1 register but the accumulators, written or not: the block takes
# its operands in window 0, and a clobber keeps the compiler from placing one
# above x31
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
