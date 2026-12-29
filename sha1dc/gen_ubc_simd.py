#!/usr/bin/env python3
"""Generate an N-lane SIMD version of sha1dc's ubc_check using GCC vector
extensions. Each vector lane checks one 64-byte block.

Usage:
  gen_ubc_simd.py ubc_check.c LANES            -> monolithic .c on stdout
  gen_ubc_simd.py ubc_check.c LANES --header K -> .h with K inline part
                                                  functions plus an inline
                                                  monolithic wrapper
  gen_ubc_simd.py ubc_check.c --bitplane       -> bit-plane filter + finish .h
                                                  on stdout (for aarch64)
  Append --tst for the NEON-friendly statement style (see below).

Translation rules:
- 'mask &= (bitwise expr);'  -> unchanged (elementwise on vectors).
- 'if (mask & (...))' guards -> dropped (running the &= is always correct).
- 'if (mask) {' wrapper      -> early-out when all lanes are already zero.
- Tail conditions 'if (!C1 || !C2 ...) mask &= ~DV;' where each Ci is
  '((X) & (1<<K))' or '!((X) & (1<<K))' ->
      keep = product of per-lane 0/1 condition values
      mask &= -keep | ~DV;
Anything else fails loudly.

With --tst, statements of the kill-when-set shapes
  ((X>>K)&1)-1 | ~DVS        (kills DVS when bit K of X is set)
  (X&(1<<K))-(1<<K) | ~DVS   (valid because no DVS bit is below K; asserted)
  C-(X&C) | ~DVS             (valid because DVS is a subset of C; asserted)
are emitted as  mask &= ~((VT)(((X) & bit) != 0) & DVS)  instead, and tail
conditions as vector comparisons. Semantically identical (the bit-position
preconditions are asserted); on NEON each test compiles to cmtst+and+bic
with no shifts. The few bit-alignment statements (<<, ~>>) stay verbatim.

The mask is spread over 4 round-robin accumulators to break the serial
dependency chain; the final result is their AND.
"""
import collections
import re
import sys

TST = '--tst' in sys.argv
BITPLANE = '--bitplane' in sys.argv
argv = [a for a in sys.argv if a not in ('--tst', '--bitplane')]
SRC = argv[1]
if BITPLANE:
    TST = True
    LANES = 4
    HEADER_PARTS = 0
else:
    LANES = int(argv[2])
    HEADER_PARTS = 0
    if len(argv) > 4 and argv[3] == '--header':
        HEADER_PARTS = int(argv[4])

VT = f'u32v{LANES}'
src = open(SRC).read()

consts = re.findall(r'static const uint32_t DV_\w+\s*=\s*\(uint32_t\)\(1\) << \d+;', src)
assert len(consts) == 32, len(consts)
DV_BIT = {m.group(1): int(m.group(2)) for m in
          re.finditer(r'static const uint32_t (DV_\w+)\s*=\s*\(uint32_t\)\(1\) << (\d+);', src)}


def balanced(s):
    return s.count('(') == s.count(')')


def strip_shift(y):
    """Split '(X>>K)' into (X, K); otherwise (y, 0)."""
    my = re.fullmatch(r'\((.*)>>(\d+)\)', y)
    if my and balanced(my.group(1)):
        return my.group(1), int(my.group(2))
    return y, 0


def tst_plain(rhs):
    """Rewrite one 'mask &= (COND | ~DVS);' rhs into tst style, or return
    None for the bit-alignment shapes (kept verbatim)."""
    m = re.fullmatch(r'\((.*) \| ~(?:\((DV_[\w|]+)\)|(DV_\w+))\);', rhs.strip())
    assert m, rhs
    cond = m.group(1)
    dvs = m.group(2) or m.group(3)
    dvbits = [DV_BIT[n] for n in dvs.split('|')]

    # bit-alignment shapes rely on the DV bit position; keep them verbatim
    if re.fullmatch(r'\(\(\(.*\)<<\d+\)\)|\(~\(.*\)\)', cond):
        return None

    # (C-(X&C)): kill when set; original keeps only C's bits when clear
    mc = re.fullmatch(r'\(((?:\(1<<\d+\))|1)-\((.*)&((?:\(1<<\d+\))|1)\)\)', cond)
    if mc and mc.group(1) == mc.group(3) and balanced(mc.group(2)):
        c = eval(mc.group(1))
        assert all((1 << b) == c for b in dvbits), (rhs, c)
        x, k = mc.group(2), 0
        if c == 1:
            x, k = strip_shift(x)
            c = 1 << k
        return f'~(({VT})((({x}) & (uint32_t){c}u) != 0) & ({dvs}));'

    # (0-(X&C)): kill when CLEAR; original kills bits below C's bit when set
    md = re.fullmatch(r'\(0-\((.*)&((?:\(1<<\d+\))|1)\)\)', cond)
    if md and balanced(md.group(1)):
        c = eval(md.group(2))
        assert all((1 << b) & (c - 1) == 0 for b in dvbits), (rhs, c)
        x, k = md.group(1), 0
        if c == 1:
            x, k = strip_shift(x)
            c = 1 << k
        return f'~(({VT})((({x}) & (uint32_t){c}u) == 0) & ({dvs}));'

    # ((X&(1<<K))-(1<<K)): kill when set; original kills bits < K when clear
    mb = re.fullmatch(r'\(\((.*)&\(1<<(\d+)\)\)-\(1<<(\d+)\)\)', cond)
    if mb and mb.group(2) == mb.group(3) and balanced(mb.group(1)):
        k = int(mb.group(2))
        assert all(b >= k for b in dvbits), (rhs, k)
        return f'~(({VT})((({mb.group(1)}) & (1u<<{k})) != 0) & ({dvs}));'

    # (((X>>K)&1)-1) or ((X&1)-1): kill when bit K (or 0) of X is set
    ma = re.fullmatch(r'\(\((.*)&1\)-1\)', cond)
    assert ma, rhs
    x, k = strip_shift(ma.group(1))
    return f'~(({VT})((({x}) & (1u<<{k})) != 0) & ({dvs}));'

m = re.search(r'void ubc_check\(const uint32_t W\[80\], uint32_t dvmask\[1\]\)\n\{\n(.*)\n\}', src, re.S)
body = m.group(1)
assert 'dvmask[0]=mask;' in body, 'body truncated: final store missing'

# ---- parse into a list of statement chunks + early-out marker position ----
stmts = []          # each entry: list of source lines (using m[0..3] accs)
marker_at = None    # index into stmts where the original 'if (mask) {' sat
acc = 0


def next_acc():
    global acc
    a = f'm[{acc}]'
    acc = (acc + 1) % 4
    return a


lines = body.split('\n')
i = 0
n_plain = n_guard = n_cond = 0
while i < len(lines):
    line = lines[i].strip()
    if not line or line == '}' or line == 'uint32_t mask = ~((uint32_t)(0));' \
       or line == 'dvmask[0]=mask;':
        i += 1
        continue
    if line == 'if (mask) {':
        marker_at = len(stmts)
        i += 1
        continue
    if line.startswith('mask &='):
        rhs = line[len('mask &='):].strip()
        t = tst_plain(rhs) if TST else None
        if t is not None:
            stmts.append(['\t' + next_acc() + ' &= ' + t])
        else:
            stmts.append(['\t' + next_acc() + ' &=' + line[len('mask &='):]])
        n_plain += 1
        i += 1
        continue
    gm = re.fullmatch(r'if \(mask & (?:\()?DV_\w+(?:\|DV_\w+)*(?:\))?\)', line)
    if gm:
        n_guard += 1
        i += 1  # drop the guard, next statement runs unconditionally
        continue
    if line == 'if (':
        cond_lines = []
        i += 1
        while True:
            l = lines[i].strip()
            i += 1
            em = re.fullmatch(r'\)\s*mask &= ~(DV_\w+);', l)
            if em:
                dv = em.group(1)
                break
            cond_lines.append(l)
        cond = ' '.join(cond_lines)
        terms = [t.strip() for t in re.split(r'\|\|', cond)]
        keeps = []
        for t in terms:
            mm2 = re.fullmatch(r'!\(!\((.*) & \(1<<(\d+)\)\)\)', t)
            if mm2:
                x, k = mm2.group(1), mm2.group(2)
                neg = True
            else:
                mm = re.fullmatch(r'!\((.*) & \(1<<(\d+)\)\)', t)
                assert mm, t
                x, k = mm.group(1), mm.group(2)
                neg = False
            if TST:
                # keep is a full-lane mask (-1 keeps) instead of 0/1;
                # each source term is a kill condition, so keep negates it
                expr = f'(({VT})((({x}) & (1u<<{k})) {"==" if neg else "!="} 0))'
            else:
                expr = f'((({x}) >> {k}) & 1)'
                if neg:
                    expr = f'({expr} ^ 1)'
            keeps.append(expr)
        n_cond += 1
        chunk = ['\t{', f'\t\t{VT} keep = {keeps[0]};']
        for k in keeps[1:]:
            chunk.append(f'\t\tkeep &= {k};')
        if TST:
            chunk.append(f'\t\t{next_acc()} &= keep | ~{dv};')
        else:
            chunk.append(f'\t\t{next_acc()} &= -keep | ~{dv};')
        chunk.append('\t}')
        stmts.append(chunk)
        continue
    raise SystemExit(f'unhandled line: {line!r}')

assert marker_at is not None

if BITPLANE:
    # Extract canonical ((w1, b1), (w2, b2)) -> want_val conditions per DV.
    def _extract_bits(expr, tested_bit):
        terms = []
        for mt in re.finditer(r'W\[(\d+)\](?:(>>|<<)(\d+))?', expr):
            w = int(mt.group(1))
            op = mt.group(2)
            sh = int(mt.group(3)) if mt.group(3) else 0
            b = tested_bit + sh if op == '>>' else (tested_bit - sh if op == '<<' else tested_bit)
            terms.append((w, b))
        assert len(terms) == 2, (expr, tested_bit, terms)
        return tuple(sorted(terms))

    dv_conds = collections.defaultdict(list)
    for chunk in stmts:
        cur_keeps = []
        for raw_line in chunk:
            ln = raw_line.strip()
            m1 = re.fullmatch(
                r'm\[\d+\] &= ~\(\(u32v4\)\(\(\((.*)\) & (?:\(1u<<(\d+)\)|\(uint32_t\)(\d+)u)\) (!=|==) 0\) & \((DV_[\w|]+)\)\);',
                ln)
            if m1:
                expr, b1, b2, op, dvs = m1.groups()
                bit = int(b1) if b1 is not None else (int(b2).bit_length() - 1)
                terms = _extract_bits(expr, bit)
                want_val = 0 if op == '!=' else 1
                for dv in dvs.split('|'):
                    dv_conds[dv].append((terms, want_val))
                continue
            m2 = re.fullmatch(r'm\[\d+\] &= \(\((~?)\(\((.*)\)(<<|>>)(\d+)\)\) \| ~(DV_\w+)\);', ln)
            if m2:
                neg, expr, op, sh, dv = m2.groups()
                dvb = DV_BIT[dv]
                tested_bit = dvb + int(sh) if op == '>>' else dvb - int(sh)
                terms = _extract_bits(expr, tested_bit)
                want_val = 0 if neg == '~' else 1
                dv_conds[dv].append((terms, want_val))
                continue
            if ln.startswith('u32v4 keep =') or ln.startswith('keep &='):
                mk = re.search(r'\(\(\((.*)\) & \(1u<<(\d+)\)\) (!=|==) 0\)', ln)
                assert mk, ln
                expr, b1, op = mk.groups()
                terms = _extract_bits(expr, int(b1))
                want_val = 1 if op == '!=' else 0
                cur_keeps.append((terms, want_val))
                continue
            mdv = re.fullmatch(r'm\[\d+\] &= keep \| ~(DV_\w+);', ln)
            if mdv:
                dv = mdv.group(1)
                for item in cur_keeps:
                    dv_conds[dv].append(item)
                cur_keeps.clear()
                continue
            assert ln in ('{', '}'), f'unexpected bitplane stmt line: {ln!r}'

    # Four bit-planes cover ~90.4% of random blocks; three inline SWAR checks
    # on bytes already extracted in lo0/lo1/hi0/w64 raise PPV from 49% to 95%.
    FAST_PLANES = {29, 4, 6, 1}
    FAMILIES = [
        ('I0',  'I',  0, [43, 44, 45, 46, 47, 48, 49, 50, 51, 52]),
        ('I2',  'I',  2, [46, 47, 48, 49, 50, 51]),
        ('II0', 'II', 0, [45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56]),
        ('II2', 'II', 2, [46, 49, 50, 51]),
    ]

    # Exact conditions checked inline by the three SWAR checks in addition to FAST_PLANES:
    #   A1 (k27): (W[t+15].b2 ^ W[t+16].b7) == 1 for I_{46..48}_2 and II_46_2
    #   A2 (k05): (W[t+15].b0 ^ W[t+16].b5) == 1 for I_{45..48}_0 and II_{45..46}_0
    #   B  (kII2_hi): (W[t-12].b5 ^ W[t-8].b30) == 0 && (W[t-13].b0 ^ W[t-8].b30) == 1
    #                 for II_{49..51}_2
    def _is_swar_covered(fname, t, cond):
        ((w1, b1), (w2, b2)), want = cond
        if want == 1 and w1 == t + 15 and b1 == 2 and w2 == t + 16 and b2 == 7:
            return (fname == 'I2' and t in (46, 47, 48)) or (fname == 'II2' and t == 46)
        if want == 1 and w1 == t + 15 and b1 == 0 and w2 == t + 16 and b2 == 5:
            return (fname in ('I0', 'II0') and t in (45, 46, 47, 48))
        if fname == 'II2' and t in (49, 50, 51):
            if want == 0 and w1 == t - 12 and b1 == 5 and w2 == t - 8 and b2 == 30:
                return True
            if want == 1 and w1 == t - 13 and b1 == 0 and w2 == t - 8 and b2 == 30:
                return True
        return False

    def _emit_bit_expr(w, b):
        if w == 64:
            return f'((w64 >> {b}) & 1u)'
        if b < 8:
            return f'((lo[{w - 32}] >> {b}) & 1u)'
        assert b >= 24, (w, b)
        return f'((hi[{w - 32}] >> {b - 24}) & 1u)'

    fast_by_fam = {}
    slow_by_dv = collections.defaultdict(list)
    need_slow = {}
    used_xors = set()

    for fname, ftype, fsub, ts in FAMILIES:
        t0 = ts[0]
        full_mask = sum(1 << (t - t0) for t in ts)
        by_rel = collections.defaultdict(int)
        ns_mask = 0
        for t in ts:
            dv = f'DV_{ftype}_{t}_{fsub}_bit'
            assert dv in dv_conds, dv
            for cond in dv_conds[dv]:
                ((w1, b1), (w2, b2)), want = cond
                if b1 in FAST_PLANES and b2 in FAST_PLANES:
                    by_rel[(b1, b2, w2 - w1, w1 - t, want)] |= 1 << (t - t0)
                    used_xors.add((b1, b2, w2 - w1))
                elif not _is_swar_covered(fname, t, cond):
                    slow_by_dv[dv].append(cond)
                    ns_mask |= 1 << (t - t0)
        fast_by_fam[fname] = (t0, full_mask, list(by_rel.items()))
        need_slow[fname] = ns_mask

    # Verify zero-block input kills 100% of DVs in the 4-plane filter alone.
    for fname, ftype, fsub, ts in FAMILIES:
        t0, full_mask, fast_terms = fast_by_fam[fname]
        z_surv = full_mask
        for (b1, b2, dw, dw1, want), smask in fast_terms:
            if want == 1:
                z_surv &= ~smask
        assert z_surv == 0, (fname, hex(z_surv))

    bp = [
        '/* Generated by gen_ubc_simd.py --bitplane from ubc_check.c. Do not edit. */',
        '#ifndef SHA1DC_UBC_CHECK_BITPLANE_H',
        '#define SHA1DC_UBC_CHECK_BITPLANE_H',
        '',
        '#ifndef SHA1DC_NO_STANDARD_INCLUDES',
        '#include <stdint.h>',
        '#endif',
        '',
        '/*',
        ' * Shift-invariant 4-bit-plane UBC filter (planes b29, b4, b6, b1 across',
        ' * W[33..64] in bits 0..31) plus 3 inline SWAR checks on bytes already',
        ' * extracted in lo0/lo1/hi0 and w64. DVs whose family bits are outside',
        ' * UBC_BP_NEED_SLOW_* have all conditions verified inline; remaining DVs',
        ' * (~0.67% of random blocks) finish in ubc_bitplane_finish().',
        ' */',
    ]
    for fname, _, _, _ in FAMILIES:
        bp.append(f'#define UBC_BP_NEED_SLOW_{fname} 0x{need_slow[fname]:x}u')
    bp.append('')

    # Emit anti-SLP exact dvmask packer directly from DV_BIT.
    bp.extend([
        'static inline __attribute__((always_inline))',
        'uint32_t ubc_bitplane_pack_exact(uint32_t s_I0, uint32_t s_I2,',
        '\t\t\t\t uint32_t s_II0, uint32_t s_II2)',
        '{',
        '\tuint32_t m = 0;',
    ])
    for fname, ftype, fsub, ts in FAMILIES:
        t0 = ts[0]
        # Group consecutive bits sharing the same shift delta (dvb - (t - t0)).
        shifts = collections.defaultdict(int)
        for t in ts:
            dv = f'DV_{ftype}_{t}_{fsub}_bit'
            src_bit = t - t0
            dst_bit = DV_BIT[dv]
            assert dst_bit >= src_bit, (dv, dst_bit, src_bit)
            shifts[dst_bit - src_bit] |= 1 << src_bit
        items = sorted(shifts.items())
        if fname == 'I0' and items[0][0] == 0:
            bp.append(f'\tm = s_I0 & 0x{items[0][1]:x}u;')
            rest = items[1:]
            guard_mask = sum(mask for _, mask in rest)
            bp.append(f'\tif (s_I0 & 0x{guard_mask:x}u) {{')
        else:
            rest = items
            bp.append(f'\tif (s_{fname}) {{')
        half = (len(rest) + 1) // 2
        part1 = ' | '.join(
            f'((s_{fname} & 0x{mask:x}u) << {sh})' if sh else f'(s_{fname} & 0x{mask:x}u)'
            for sh, mask in rest[:half])
        part2 = ' | '.join(
            f'((s_{fname} & 0x{mask:x}u) << {sh})' if sh else f'(s_{fname} & 0x{mask:x}u)'
            for sh, mask in rest[half:])
        bp.append(f'\t\tuint32_t t = {part1};')
        bp.append('\t\t__asm__("" : "+r"(t));')
        if part2:
            bp.append(f'\t\tm |= t | {part2};')
        else:
            bp.append('\t\tm |= t;')
        bp.append('\t}')
    bp.extend([
        '\treturn m;',
        '}',
        '',
    ])

    # Emit full 95%-PPV filter for the epilogue (C90 declaration order).
    bp.extend([
        'static inline __attribute__((always_inline))',
        'uint32_t ubc_bitplane_filter(uint32_t b29, uint32_t b4, uint32_t b6, uint32_t b1,',
        '\t\t\t     uint32_t lo60, uint32_t lo36, uint32_t hi40, uint32_t w64,',
        '\t\t\t     uint32_t *out_I0, uint32_t *out_I2,',
        '\t\t\t     uint32_t *out_II0, uint32_t *out_II2)',
        '{',
    ])
    for (b1, b2, dw) in sorted(used_xors):
        rhs = f'b{b1} ^ b{b2}' if dw == 0 else f'b{b1} ^ (b{b2} >> {dw})'
        bp.append(f'\tuint32_t x_{b1}_{b2}_{dw} = {rhs};')
    bp.extend([
        '\tuint32_t x27, k27, x05, k05, h30, fII2, kII2_hi;',
        '\tuint32_t k_I0, s_I0, k_I2, s_I2, k_II0, s_II0, k_II2, s_II2;',
        '',
        '\tx27 = (lo60 >> 10) ^ ((lo60 >> 23) | ((w64 << 9) & 0x10000u));',
        '\tk27 = (((~x27) & 0x00010101u) * 0x01020400u) >> 24;',
        '\tx05 = lo60 ^ ((lo60 >> 13) | ((w64 << 19) & 0x01000000u));',
        '\tk05 = (((~x05) & 0x01010101u) * 0x01020408u) >> 24;',
        '\th30 = hi40 >> 14;',
        '\tfII2 = (((lo36 >> 13) ^ h30) | ~(lo36 ^ h30)) & 0x00010101u;',
        '\tkII2_hi = (fII2 * 0x08102000u) >> 24;',
        '',
    ])
    swar_extra = {
        'I0': '(k05 << 2)',
        'I2': 'k27',
        'II0': 'k05',
        'II2': '(k27 & 1u) | kII2_hi',
    }
    for fname, _, _, _ in FAMILIES:
        t0, full_mask, fast_terms = fast_by_fam[fname]
        by_mask = collections.defaultdict(list)
        for key, smask in fast_terms:
            by_mask[smask].append(key)
        full_parts = []
        for (b1, b2, dw, dw1, want) in sorted(by_mask.pop(full_mask, [])):
            sh = t0 + dw1 - 33
            xv = f'x_{b1}_{b2}_{dw}'
            if want == 1:
                xv = f'(~{xv})'
            if sh > 0:
                full_parts.append(f'({xv} >> {sh})')
            elif sh < 0:
                full_parts.append(f'({xv} << {-sh})')
            else:
                full_parts.append(xv)
        full_parts.append(swar_extra[fname])
        bp.append(f'\tk_{fname} = ' + ' | '.join(full_parts) + ';')
        for smask, items in sorted(by_mask.items(), key=lambda kv: -bin(kv[0]).count('1')):
            parts_s = []
            for (b1, b2, dw, dw1, want) in sorted(items):
                sh = t0 + dw1 - 33
                xv = f'x_{b1}_{b2}_{dw}'
                if want == 1:
                    xv = f'(~{xv})'
                if sh > 0:
                    parts_s.append(f'({xv} >> {sh})')
                elif sh < 0:
                    parts_s.append(f'({xv} << {-sh})')
                else:
                    parts_s.append(xv)
            bp.append(f'\tk_{fname} |= (' + ' | '.join(parts_s) + f') & 0x{smask:x}u;')
        bp.append(f'\ts_{fname} = (~k_{fname}) & 0x{full_mask:x}u;')
        bp.append(f'\t*out_{fname} = s_{fname};')
    bp.extend([
        '\treturn s_I0 | s_I2 | s_II0 | s_II2;',
        '}',
        '',
        '/* Exact slow-path finisher for residual conditions not covered inline. */',
        'static inline __attribute__((always_inline))',
        'uint32_t ubc_bitplane_finish(const uint8_t lo[32], const uint8_t hi[32],',
        '\t\t\t     uint32_t w64, uint32_t s_I0, uint32_t s_I2,',
        '\t\t\t     uint32_t s_II0, uint32_t s_II2)',
        '{',
        '\tuint32_t dvmask = 0;',
    ])
    for fname, ftype, fsub, ts in FAMILIES:
        t0 = ts[0]
        bp.append(f'\tif (s_{fname}) {{')
        for t in ts:
            dv = f'DV_{ftype}_{t}_{fsub}_bit'
            bit = 1 << (t - t0)
            conds = slow_by_dv[dv]
            if not conds:
                bp.append(f'\t\tif (s_{fname} & 0x{bit:x}u)')
                bp.append(f'\t\t\tdvmask |= (1u << {DV_BIT[dv]});')
            else:
                checks = [f'(({_emit_bit_expr(w1, b1)} ^ {_emit_bit_expr(w2, b2)}) == {want}u)'
                          for ((w1, b1), (w2, b2)), want in conds]
                bp.append(f'\t\tif ((s_{fname} & 0x{bit:x}u) && ' + ' && '.join(checks) + ')')
                bp.append(f'\t\t\tdvmask |= (1u << {DV_BIT[dv]});')
        bp.append('\t}')
    bp.extend([
        '\treturn dvmask;',
        '}',
        '',
        '#endif /* SHA1DC_UBC_CHECK_BITPLANE_H */',
    ])
    print('\n'.join(bp))
    n_slow = sum(len(v) for v in slow_by_dv.values())
    sys.stderr.write(f'bitplane: dvs={len(dv_conds)} xors={len(used_xors)} slow_conds={n_slow} '
                     f'need_slow=({hex(need_slow["I0"])},{hex(need_slow["I2"])},'
                     f'{hex(need_slow["II0"])},{hex(need_slow["II2"])})\n')
    sys.exit(0)

# ---- emit ----
out = []
out.append(f'/* Generated by gen_ubc_simd.py from ubc_check.c ({LANES} lanes). Do not edit. */')
guard = f'UBC_CHECK_V{LANES}_H'
if HEADER_PARTS:
    out.append(f'#ifndef {guard}\n#define {guard}')
out.append('#include <stdint.h>\n')
out.append(f'typedef uint32_t {VT} __attribute__((vector_size({LANES * 4})));\n')
out.append(f'''static inline __attribute__((always_inline)) int ubc_v{LANES}_all_zero(const {VT} *v)
{{
	uint32_t a = 0;
	int i;
	for (i = 0; i < {LANES}; i++)
		a |= (*v)[i];
	return a == 0;
}}
''')
out.append('#ifndef SHA1DC_UBC_DV_BITS\n#define SHA1DC_UBC_DV_BITS')
out.extend(consts)
out.append('#endif /* SHA1DC_UBC_DV_BITS */')
out.append('''
#ifndef SHA1DC_UBC_INLINE
#define SHA1DC_UBC_INLINE static inline __attribute__((always_inline))
#endif
''')

if not HEADER_PARTS:
    out.append(f'void ubc_check_v{LANES}(const {VT} W[65], {VT} dvmask[1])')
    out.append('{')
    out.append(f'\t{VT} m[4] = {{ ~({VT}){{0}}, ~({VT}){{0}}, ~({VT}){{0}}, ~({VT}){{0}} }};\n')
    for idx, chunk in enumerate(stmts):
        if idx == marker_at:
            out.append('\tm[0] &= m[1] & m[2] & m[3];')
            out.append(f'\tm[1] = m[2] = m[3] = ~({VT}){{0}};')
            out.append(f'\tif (ubc_v{LANES}_all_zero(&m[0])) {{ dvmask[0] = m[0]; return; }}')
        out.extend(chunk)
    out.append('\tdvmask[0] = m[0] & m[1] & m[2] & m[3];')
    out.append('}')
else:
    K = HEADER_PARTS
    per = (len(stmts) + K - 1) // K
    bounds = [min(k * per, len(stmts)) for k in range(K + 1)]
    # early-out goes at the first part boundary at or after the marker
    eo_part = min(k for k in range(1, K + 1) if bounds[k] >= marker_at)
    for k in range(K):
        out.append(f'SHA1DC_UBC_INLINE void ubc_check_v{LANES}_part{k}(const {VT} W[65], {VT} m[4])')
        out.append('{')
        for chunk in stmts[bounds[k]:bounds[k + 1]]:
            out.extend(chunk)
        out.append('}\n')
    out.append(f'#define UBC_V{LANES}_NPARTS {K}')
    out.append(f'#define UBC_V{LANES}_EARLYOUT_AFTER_PART {eo_part}\n')
    out.append(f'SHA1DC_UBC_INLINE void ubc_check_v{LANES}_inline(const {VT} W[65], {VT} dvmask[1])')
    out.append('{')
    out.append(f'\t{VT} m[4] = {{ ~({VT}){{0}}, ~({VT}){{0}}, ~({VT}){{0}}, ~({VT}){{0}} }};\n')
    for k in range(K):
        out.append(f'\tubc_check_v{LANES}_part{k}(W, m);')
        if k + 1 == eo_part:
            out.append('\tm[0] &= m[1] & m[2] & m[3];')
            out.append(f'\tm[1] = m[2] = m[3] = ~({VT}){{0}};')
            out.append(f'\tif (ubc_v{LANES}_all_zero(&m[0])) {{ dvmask[0] = m[0]; return; }}')
    out.append('\tdvmask[0] = m[0] & m[1] & m[2] & m[3];')
    out.append('}')
    out.append(f'#endif /* {guard} */')

print('\n'.join(out))
sys.stderr.write(f'plain={n_plain} guards={n_guard} cond={n_cond} stmts={len(stmts)} marker={marker_at}\n')
