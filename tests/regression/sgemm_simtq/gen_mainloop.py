#!/usr/bin/env python3
"""Generates the hand-scheduled main loop of sgemm_simtq (GEN=1): one asm block with
fixed registers that runs CUTLASS MmaPipelined's K loop (two shared-memory stages,
K tiles of BK, global loads staged in integer registers, register double-buffered
fragments) and leaves the accumulators in the shared-memory C tile.

Usage: gen_mainloop.py <CONFIGS...>  (the -D flags of the build), output on stdout.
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
    v = D.get(name, default)
    return int(v, 0) if isinstance(v, str) else v


BM, BN, BK = knob('BM', 128), knob('BN', 128), knob('BK', 8)
LM, LN, ILV = knob('LM', 4), knob('LN', 8), knob('ILV', 2)
IM, IN = knob('IM', 2), knob('IN', 2)
PAD, FDB = knob('PAD', 4), knob('FDB', 1)
CPA = knob('CPA', 0)        # CUTLASS multistage: STAGES shared-memory stages filled by 4 B cp.async (VX_CFG_EXT_CPA_ENABLE)
STAGES = knob('STAGES', 4) if CPA else 2
TM, TN = 4 * IM, 4 * IN
WTM, WTN = LM * TM, LN * TN
WARPS = (BM // WTM) * (BN // WTN)
T = WARPS * 32
PA, PB = BM + PAD, BN + PAD            # stage pitches (floats)
OFFB = BK * PA                         # B's offset in a stage (floats)
STAGE = BK * (PA + PB)                 # floats per stage
ROWS = T // BK                         # rows per global-load pass
ITA, ITB = BM // ROWS, BN // ROWS
CP = BN + PAD                          # C tile pitch (floats)
assert BM % ROWS == 0 and BN % ROWS == 0

NFREG = TM * TN + (2 if FDB else 1) * (TM + TN)
if NFREG > 32:
    sys.stdout.write('#error "GEN: %dx%d thread tile needs %d FP registers, the ISA has 32"\n' % (TM, TN, NFREG))
    sys.exit(0)

BANKS = knob('VX_CFG_NUM_GPR_BANKS', 4)
RBANK = knob('RBANK', 0)        # bank-aware register allocation (the operand collector reads 1 register per bank per cycle)
NB = 2 if FDB else 1
frag_regs = list(range(TM * TN, 32))
acc_regs = list(range(TM * TN))


def take(pool_, bank):
    for r in pool_:
        if bank is None or r % BANKS == bank:
            pool_.remove(r)
            return r
    r = pool_[0]
    pool_.remove(r)
    return r


A_REG, B_REG, ACC_REG = {}, {}, {}
LDSQ = knob('LDSQ', 0)    # fragments by vx_flw.q (aligned quads; VX_CFG_EXT_LDST_WIDE_ENABLE)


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


if LDSQ:
    # 32 registers: fragment quads at aligned groups, accumulators in the rest, bank-matched
    r = 32 - NB * (TM + TN)
    for buf in range(NB):
        for m in range(TM):
            A_REG[(buf, m)] = r; r += 1
        for n in range(TN):
            B_REG[(buf, n)] = r; r += 1
    pairs = [(m, n) for m in range(TM) for n in range(TN)]
    slots = list(range(0, 32 - NB * (TM + TN)))
    bank = lambda x: x % BANKS
    ok = lambda p, sl: (not RBANK) or all(bank(sl) != bank(A_REG[(b, p[0])]) and bank(sl) != bank(B_REG[(b, p[1])]) for b in range(NB))
    asg = match(pairs, slots, ok) or match(pairs, slots, lambda p, sl: True)
    for p, sl in asg.items():
        ACC_REG[p] = sl
elif RBANK and BANKS == 4:

    # A[m] in banks 0/1, B[n] in banks 2/3; an accumulator takes the bank of its
    # A's or its B's partner, so the three sources of an FMA sit in three banks
    fpool = list(range(32))
    for buf in range(NB):
        for m in range(TM):
            A_REG[(buf, m)] = take(fpool, m % 2)
        for n in range(TN):
            B_REG[(buf, n)] = take(fpool, 2 + n % 2)
    for m in range(TM):
        for n in range(TN):
            ACC_REG[(m, n)] = take(fpool, (1 - m % 2) if n < TN // 2 else (3 - n % 2))
else:
    for buf in range(NB):
        for m in range(TM):
            A_REG[(buf, m)] = frag_regs[buf * (TM + TN) + m]
        for n in range(TN):
            B_REG[(buf, n)] = frag_regs[buf * (TM + TN) + TM + n]
    for m in range(TM):
        for n in range(TN):
            ACC_REG[(m, n)] = acc_regs[m * TN + n]
ACC = lambda m, n: 'f%d' % ACC_REG[(m, n)]
FA = lambda buf, m: 'f%d' % A_REG[(buf, m)]
FB = lambda buf, n: 'f%d' % B_REG[(buf, n)]

pool = ['s1', 's2', 's3', 's4', 's5', 's6', 's7', 's8', 's9', 's10', 'a0', 'a1', 'a2', 'a3', 'a4', 'a5', 'a6', 'a7',
        't0', 't1', 't2', 't3', 't4', 't5', 't6', 'ra']
used = []


def reg():
    r = pool.pop(0)
    used.append(r)
    return r


out = []
emit = out.append

# parameters (gen_params_t, 8 B fields)
P = ['fa', 'fb', 'sa', 'sb', 'ga', 'gb', 'gstep', 'bar_id', 'bar_n', 'npairs', 'cs']
PIDX = {n: i for i, n in enumerate(P)}
r_p = '%[p]'

# fragment bases per (stage, operand, k): base registers covering k ranges
frag_base = {}   # (stage, op, k) -> (reg, imm)
inner_a = (IM - 1) * LM * 16 + 12
inner_b = (IN - 1) * LN * 16 + 12


def ksplit(pitch, inner):
    # the k ranges one base register covers, as (first k, byte offset of its base from the stage)
    res, k = [], 0
    while k < BK:
        boff = k * pitch * 4
        res.append((k, boff))
        while k < BK and k * pitch * 4 + inner - boff <= 2047:
            k += 1
    return res


CEN = 2048
# Part 1 (current ISA) addressing for the multistage loop: fixed per-stage fragment bases and
# pointer-chained copy addresses (CPA_ADDR=1); 0 keeps the per-tile recomputation
CPA_FIXB = CPA and knob('CPA_ADDR', 1) and \
    all((BK - 1) * p * 4 + inner - CEN <= 2047 for p, inner in ((PA, inner_a), (PB, inner_b)))
if not CPA:
    tmp = reg()
    emit('ld %s, %d(%s)' % (tmp, 8 * PIDX['fa'], r_p))
    tmpb = reg()
    emit('ld %s, %d(%s)' % (tmpb, 8 * PIDX['fb'], r_p))
    for st in range(2):
        for op, src, pitch, inner in (('A', tmp, PA, inner_a), ('B', tmpb, PB, inner_b)):
            k = 0
            while k < BK:
                boff = (st * STAGE + k * pitch) * 4
                r = reg()
                emit('li %s, %d' % (r, boff))
                emit('add %s, %s, %s' % (r, r, src))
                while k < BK and (k * pitch) * 4 + inner - (boff - st * STAGE * 4) <= 2047:
                    frag_base[(st, op, k)] = (r, (st * STAGE + k * pitch) * 4 - boff)
                    k += 1
    pool.insert(0, tmp)
    pool.insert(1, tmpb)
    used.remove(tmp)
    used.remove(tmpb)
elif CPA_FIXB:
    # one base per stage and operand for the whole run, centred on the K tile so the
    # 12-bit immediate offsets (-2048..2047) reach every k: no per-tile base arithmetic
    tmp = reg()
    emit('ld %s, %d(%s)' % (tmp, 8 * PIDX['fa'], r_p))
    tmpb = reg()
    emit('ld %s, %d(%s)' % (tmpb, 8 * PIDX['fb'], r_p))
    for st in range(STAGES):
        for op, src, pitch in (('A', tmp, PA), ('B', tmpb, PB)):
            r = reg()
            emit('li %s, %d' % (r, st * STAGE * 4 + CEN))
            emit('add %s, %s, %s' % (r, r, src))
            for k in range(BK):
                frag_base[(st, op, k)] = (r, k * pitch * 4 - CEN)
    pool.insert(0, tmp)
    pool.insert(1, tmpb)
    used.remove(tmp)
    used.remove(tmpb)
    set_bases = lambda sid, st: []
    bind = lambda sid, st: None
else:
    # two base sets (this tile's stage, the next tile's), recomputed per tile from the stage-0 bases
    r_fa0, r_fb0 = reg(), reg()
    emit('ld %s, %d(%s)' % (r_fa0, 8 * PIDX['fa'], r_p))
    emit('ld %s, %d(%s)' % (r_fb0, 8 * PIDX['fb'], r_p))
    splitA, splitB = ksplit(PA, inner_a), ksplit(PB, inner_b)
    bset = [[reg() for _ in range(len(splitA) + len(splitB))] for _ in range(2)]

    def set_bases(sid, st):
        ins = []
        for idx, (op, src, split) in enumerate((('A', r_fa0, splitA), ('B', r_fb0, splitB))):
            for j, (k0, boff) in enumerate(split):
                r = bset[sid][(0 if op == 'A' else len(splitA)) + j]
                ins += ['li %s, %d' % (r, st * STAGE * 4 + boff), 'add %s, %s, %s' % (r, r, src)]
        return ins

    def bind(sid, st):
        for op, split, off in (('A', splitA, 0), ('B', splitB, len(splitA))):
            for j, (k0, boff) in enumerate(split):
                kend = split[j + 1][0] if j + 1 < len(split) else BK
                for k in range(k0, kend):
                    pitch = PA if op == 'A' else PB
                    frag_base[(st, op, k)] = (bset[sid][off + j], k * pitch * 4 - boff)

# STS base (stage 0); stage 1 through r_tmp. Offsets i * ROWS * 4 inside
r_sa = reg()
r_sb = reg()
emit('ld %s, %d(%s)' % (r_sa, 8 * PIDX['sa'], r_p))
emit('ld %s, %d(%s)' % (r_sb, 8 * PIDX['sb'], r_p))
assert (max(ITA, ITB) - 1) * ROWS * 4 <= 2047

# global pointers (pass rows gstep apart, reached through r_tmp)
r_ga, r_gb = reg(), reg()
emit('ld %s, %d(%s)' % (r_ga, 8 * PIDX['ga'], r_p))
emit('ld %s, %d(%s)' % (r_gb, 8 * PIDX['gb'], r_p))
r_gs = None
if ITA > 1 or ITB > 1:
    r_gs = reg()
    emit('ld %s, %d(%s)' % (r_gs, 8 * PIDX['gstep'], r_p))
r_tmp = reg()
r_ra = [reg() for _ in range(ITA)] if not CPA else []
r_rb = [reg() for _ in range(ITB)] if not CPA else []
r_cnt, r_bid, r_bn = reg(), reg(), reg()
emit('ld %s, %d(%s)' % (r_cnt, 8 * PIDX['npairs'], r_p))
emit('ld %s, %d(%s)' % (r_bid, 8 * PIDX['bar_id'], r_p))
emit('ld %s, %d(%s)' % (r_bn, 8 * PIDX['bar_n'], r_p))


def barrier():
    emit('.insn r 0x0b, 4, 0, x0, %s, %s' % (r_bid, r_bn))


def ldg(goff):
    ins = []
    for base, dst in ((r_ga, r_ra), (r_gb, r_rb)):
        for i, r in enumerate(dst):
            if i == 0:
                ins.append('lw %s, %d(%s)' % (r, goff, base))
            else:
                ins.append('add %s, %s, %s' % (r_tmp, base if i == 1 else r_tmp, r_gs))
                ins.append('lw %s, %d(%s)' % (r, goff, r_tmp))
    return ins


def sts(st):
    ins = []
    for base, src in ((r_sa, r_ra), (r_sb, r_rb)):
        b = base
        if st == 1:
            ins += ['li %s, %d' % (r_tmp, STAGE * 4), 'add %s, %s, %s' % (r_tmp, r_tmp, base)]
            b = r_tmp
        ins += ['sw %s, %d(%s)' % (r, i * ROWS * 4, b) for i, r in enumerate(src)]
    return ins


def lds(buf, st, k):
    ins = []
    ra, ia = frag_base[(st, 'A', k)]
    rb, ib = frag_base[(st, 'B', k)]
    if LDSQ:
        # vx_flw.q (custom-3 funct3 4): one 16 B load per 4x4 sub-tile row/column group
        for i in range(IM):
            q = A_REG[(buf, i * 4)]
            assert q % 4 == 0 and (ia + i * LM * 16) % 16 == 0
            ins.append('.insn i 0x7b, 4, f%d, %d(%s)' % (q, ia + i * LM * 16, ra))
        for j in range(IN):
            q = B_REG[(buf, j * 4)]
            assert q % 4 == 0 and (ib + j * LN * 16) % 16 == 0
            ins.append('.insn i 0x7b, 4, f%d, %d(%s)' % (q, ib + j * LN * 16, rb))
        return ins
    for i in range(IM):
        for e in range(4):
            ins.append('flw %s, %d(%s)' % (FA(buf, i * 4 + e), ia + i * LM * 16 + e * 4, ra))
    for j in range(IN):
        for e in range(4):
            ins.append('flw %s, %d(%s)' % (FB(buf, j * 4 + e), ib + j * LN * 16 + e * 4, rb))
    return ins


def mma(buf):
    res = []
    for m in range(TM):
        for n in range(TN):
            res.append('fmadd.s %s, %s, %s, %s, rne' % (ACC(m, n), FA(buf, m), FB(buf, n), ACC(m, n)))
    return res


def interleave(fmas, others, every=2):
    res, o, i = [], list(others), 0
    for f in fmas:
        res.append(f)
        if o and (i % every) == every - 1:
            res.append(o.pop(0))
        i += 1
    return res + o


# zero the accumulators
for m in range(TM):
    for n in range(TN):
        emit('fmv.w.x %s, x0' % ACC(m, n))

if not CPA:
    # prologue: tile 0 to stage 0, its first fragments
    for x in ldg(0):
        emit(x)
    for x in sts(0):
        emit(x)
    barrier()
    if FDB:
        for x in lds(0, 0, 0):
            emit(x)

    # two K tiles per iteration, so the stages are fixed per tile
    emit('1:')
    for half in range(2):
        st, nst = half, 1 - half
        for kk in range(BK):
            pre, others = [], []
            if not FDB:
                pre += lds(0, st, kk)
            if kk == BK - 1:
                pre += sts(nst)
                pre.append('BAR')
            if FDB:
                if kk == BK - 1:
                    others += lds((kk + 1) % 2, nst, 0)
                else:
                    others += lds((kk + 1) % 2, st, kk + 1)
            if kk == 0:
                others = ldg((half + 1) * BK * 4) + others  # the next K tile, stored at kk = BK - 1
            for x in pre:
                barrier() if x == 'BAR' else emit(x)
            for x in interleave(mma((kk % 2) if FDB else 0), others):
                emit(x)
    for r in (r_ga, r_gb):
        emit('addi %s, %s, %d' % (r, r, 2 * BK * 4))
    emit('addi %s, %s, -1' % (r_cnt, r_cnt))
    emit('bnez %s, 1b' % r_cnt)
else:
    # CUTLASS MmaMultistage with 4 B cp.async.ca: each thread copies its A and B
    # elements of a K tile straight into their transposed shared-memory slots;
    # STAGES - 1 tiles in flight; tile t's copies go out at its first k step.
    assert FDB and STAGES % 2 == 0
    r_tok = reg()

    def cpa_tile(tile_off, st):
        # copies of the K tile tile_off K tiles ahead of the global pointers, into stage st
        ins = []
        for gbase, sbase, n in ((r_ga, r_sa, ITA), (r_gb, r_sb, ITB)):
            ins += ['li %s, %d' % (r_tok, st * STAGE * 4), 'add %s, %s, %s' % (r_tok, r_tok, sbase)]
            for i in range(n):
                if i == 0:
                    ins.append('addi %s, %s, %d' % (r_tmp, gbase, tile_off * BK * 4))
                else:
                    ins.append('add %s, %s, %s' % (r_tmp, r_tmp, r_gs))
                    ins.append('addi %s, %s, %d' % (r_tok, r_tok, ROWS * 4))
                ins.append('.insn r 0x0b, 3, 7, x2, %s, %s' % (r_tmp, r_tok))
        return ins

    if CPA_FIXB:
        # pointer chains: r_ga/r_gb at the next tile to copy, r_sa/r_sb at its stage's slots
        r_stg, r_stg3 = reg(), reg()
        emit('li %s, %d' % (r_stg, STAGE * 4))
        emit('li %s, %d' % (r_stg3, (STAGES - 1) * STAGE * 4))

        def cpa_tile(tile_off, st):
            ins = []
            for gbase, sbase, n in ((r_ga, r_sa, ITA), (r_gb, r_sb, ITB)):
                for i in range(n):
                    if i == 0:
                        src, dst = gbase, sbase
                    else:
                        ins.append('add %s, %s, %s' % (r_tmp, gbase if i == 1 else r_tmp, r_gs))
                        ins.append('addi %s, %s, %d' % (r_tok, sbase if i == 1 else r_tok, ROWS * 4))
                        src, dst = r_tmp, r_tok
                    ins.append('.insn r 0x0b, 3, 7, x2, %s, %s' % (src, dst))
                ins.append('addi %s, %s, %d' % (gbase, gbase, BK * 4))
                if st == STAGES - 1:
                    ins.append('sub %s, %s, %s' % (sbase, sbase, r_stg3))
                else:
                    ins.append('add %s, %s, %s' % (sbase, sbase, r_stg))
            return ins

    def wait_bar(n):
        emit('.insn r 0x0b, 2, 7, %s, x0, x%d' % (r_tok, n))
        emit('or %s, %s, %s' % (r_tok, r_tok, r_bid))
        emit('.insn r 0x0b, 4, 0, x0, %s, %s' % (r_tok, r_bn))

    # CPA_PAIR=1: one copy group, one wait and one barrier per 2 K tiles (stage pairs:
    # pair p+1 is copied while pair p is computed; wait 0 + barrier at the pair's end)
    PAIR = knob('CPA_PAIR', 0)
    if PAIR:
        assert CPA_FIXB and STAGES == 4
        for t in range(2):
            for x in cpa_tile(t, t):
                emit(x)
        emit('.insn r 0x0b, 1, 7, x0, x0, x0')
        wait_bar(0)
        # tile t + 2 is copied at tile t: the stage tile t - 2 used is free only after the
        # barrier at the end of pair (t - 2, t - 1), so tile t + 2's copies wait for it
        bind(0, 0)
        for x in lds(0, 0, 0):
            emit(x)
        emit('1:')
        for t in range(STAGES):
            st, nst = t, (t + 1) % STAGES
            for kk in range(BK):
                others = []
                if kk == 0:
                    # tile t + 2 into the stage tile t - 2 used (free since the last barrier);
                    # the pair's one group commits after its second tile's copies
                    others += cpa_tile(t + 2, (t + 2) % STAGES)
                    if t % 2 == 1:
                        others.append('.insn r 0x0b, 1, 7, x0, x0, x0')
                if kk == BK - 1:
                    if t % 2 == 1:
                        wait_bar(0)
                    others += lds((kk + 1) % 2, nst, 0)
                else:
                    others += lds((kk + 1) % 2, st, kk + 1)
                for x in interleave(mma(kk % 2), others):
                    emit(x)
        emit('addi %s, %s, -1' % (r_cnt, r_cnt))
        emit('bnez %s, 1b' % r_cnt)
    # prologue: tiles 0 .. STAGES-2, one group each
    for t in range(STAGES - 1 if not PAIR else 0):
        for x in cpa_tile(t, t):
            emit(x)
        emit('.insn r 0x0b, 1, 7, x0, x0, x0')
    if not PAIR:
        wait_bar(STAGES - 2)
        for x in set_bases(0, 0):
            emit(x)
        bind(0, 0)
        for x in lds(0, 0, 0):
            emit(x)
        emit('1:')
    for t in range(STAGES if not PAIR else 0):
        st, nst = t, (t + 1) % STAGES
        sid, nsid = t % 2, (t + 1) % 2
        bind(sid, st)
        for kk in range(BK):
            others = []
            if kk == 0:
                # tile t + STAGES - 1 into the stage tile t - 1 used; the next tile's bases
                others += cpa_tile(t + STAGES - 1, (t + STAGES - 1) % STAGES)
                others.append('.insn r 0x0b, 1, 7, x0, x0, x0')
                others += set_bases(nsid, nst)
            if kk == BK - 1:
                wait_bar(STAGES - 2)
                bind(nsid, nst)
                others += lds((kk + 1) % 2, nst, 0)
            else:
                others += lds((kk + 1) % 2, st, kk + 1)
            for x in interleave(mma(kk % 2), others):
                emit(x)
    if not PAIR:
        if not CPA_FIXB:
            for r in (r_ga, r_gb):
                emit('addi %s, %s, %d' % (r, r, STAGES * BK * 4))
        emit('addi %s, %s, -1' % (r_cnt, r_cnt))
        emit('bnez %s, 1b' % r_cnt)

# accumulators to the shared-memory C tile (row pitch CP floats)
barrier()
r_c = r_ga
r_t = r_gb
emit('ld %s, %d(%s)' % (r_c, 8 * PIDX['cs'], r_p))
for i in range(IM):
    for e in range(4):
        row = i * LM * 4 + e
        emit('li %s, %d' % (r_t, row * CP * 4))
        emit('add %s, %s, %s' % (r_t, r_t, r_c))
        for j in range(IN):
            for f in range(4):
                emit('fsw %s, %d(%s)' % (ACC(i * 4 + e, j * 4 + f), (j * LN * 4 + f) * 4, r_t))

clob = ', '.join('"%s"' % r for r in sorted(set(used + [r_c, r_t]))) + ', ' + \
       ', '.join('"f%d"' % i for i in range(32))
print('// generated by gen_mainloop.py: %s' % ' '.join(sys.argv[1:]))
print('#define GEN_CP %d' % CP)
print('#define GEN_TILES_PER_ITER %d' % (STAGES if CPA else 2))
print('struct gen_params_t { uint64_t %s; };' % ', '.join(P))
print('static inline __attribute__((always_inline)) void gen_mainloop(const gen_params_t* p) {')
print('  __asm__ volatile (')
for l in out:
    print('    "%s\\n\\t"' % l)
print('    :: [p] "r"(p) : %s, "memory");' % clob)
print('}')
