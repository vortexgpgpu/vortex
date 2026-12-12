#!/usr/bin/env python3
"""Generates the hand-scheduled main loop of sgemm_simt (GEN=1): one asm block with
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
if RBANK and BANKS == 4:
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
r_ra = [reg() for _ in range(ITA)]
r_rb = [reg() for _ in range(ITB)]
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
    for i in range(IM):
        for e in range(4):
            ins.append('flw %s, %d(%s)' % (FA(buf, i * 4 + e), ia + i * LM * 16 + e * 4, ra))
    rb, ib = frag_base[(st, 'B', k)]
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
print('#define GEN_TILES_PER_ITER %d' % 2)
print('struct gen_params_t { uint64_t %s; };' % ', '.join(P))
print('static inline __attribute__((always_inline)) void gen_mainloop(const gen_params_t* p) {')
print('  __asm__ volatile (')
for l in out:
    print('    "%s\\n\\t"' % l)
print('    :: [p] "r"(p) : %s, "memory");' % clob)
print('}')
