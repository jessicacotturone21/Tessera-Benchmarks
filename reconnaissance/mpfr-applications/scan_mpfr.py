#!/usr/bin/env python3
"""Scan C/C++ trees for MPFR/MPC/MPFI call sequences that have an MPFR fast path.
Usage: scan_mpfr.py <dir> [<dir>...]   -> prints  PATTERN file:line  snippet
Heuristic: extracts calls `mpfr_xxx(args)` with args split at top-level commas,
then checks nearby-call patterns within a window of W calls in the same file.
"""
import os, re, sys, collections

W = 6
EXT = ('.c', '.h', '.cc', '.cpp', '.hpp', '.cxx', '.hh', '.inl', '.C', '.tcc', '.ipp')
CALL = re.compile(r'\b(mpfr|mpc|mpfi)_([a-z0-9_]+)\s*\(')

def split_args(s, i):
    depth, cur, out = 0, [], []
    while i < len(s):
        ch = s[i]
        if ch == '(':
            depth += 1; cur.append(ch)
        elif ch == ')':
            if depth == 0:
                out.append(''.join(cur).strip()); return out, i
            depth -= 1; cur.append(ch)
        elif ch == ',' and depth == 0:
            out.append(''.join(cur).strip()); cur = []
        else:
            cur.append(ch)
        i += 1
    return None, i

def norm(a):
    a = re.sub(r'\s+', '', a)
    a = re.sub(r'^&', '', a)
    return a

def calls_of(text):
    res = []
    for m in CALL.finditer(text):
        # skip declarations/defs: preceded by type words on same line
        ls = text.rfind('\n', 0, m.start()) + 1
        pre = text[ls:m.start()]
        if re.search(r'\b(int|void|static|extern|define|__MPFR_DECLSPEC|MPFR_API)\b', pre) and '=' not in pre and 'return' not in pre:
            continue
        args, end = split_args(text, m.end())
        if args is None:
            continue
        line = text.count('\n', 0, m.start()) + 1
        res.append((line, m.group(1) + '_' + m.group(2), [norm(a) for a in args]))
    return res

ONE = {'1', '1UL', '1L', '1u', '1ul', '1.0', '(unsignedlong)1', '1U'}

def scan_file(path):
    try:
        text = open(path, errors='replace').read()
    except Exception:
        return []
    cs = calls_of(text)
    hits = []
    def H(tag, i, j=None):
        a = cs[i]
        hits.append((tag, path, a[0], cs[j][0] if j is not None else a[0]))
    for i, (ln, f, a) in enumerate(cs):
        win = cs[i + 1:i + 1 + W]
        # sin/cos same arg
        pairs = {('mpfr_sin', 'mpfr_cos'): 'SINCOS', ('mpfr_cos', 'mpfr_sin'): 'SINCOS',
                 ('mpfr_sinh', 'mpfr_cosh'): 'SINHCOSH', ('mpfr_cosh', 'mpfr_sinh'): 'SINHCOSH',
                 ('mpc_sin', 'mpc_cos'): 'MPC_SINCOS', ('mpc_cos', 'mpc_sin'): 'MPC_SINCOS',
                 ('mpfi_sin', 'mpfi_cos'): 'MPFI_SINCOS', ('mpfi_cos', 'mpfi_sin'): 'MPFI_SINCOS'}
        for j, (ln2, f2, a2) in enumerate(win):
            if (f, f2) in pairs and len(a) > 1 and len(a2) > 1 and a[1] == a2[1]:
                H(pairs[(f, f2)], i, i + 1 + j)
        # sqrt then ui_div(1,.) / div(one,.)
        if f == 'mpfr_sqrt' and len(a) >= 2:
            for j, (ln2, f2, a2) in enumerate(win):
                if f2 == 'mpfr_ui_div' and len(a2) > 2 and a2[1] in ONE and a2[2] == a[0]:
                    H('RECSQRT', i, i + 1 + j)
                if f2 == 'mpfr_si_div' and len(a2) > 2 and a2[1] in ONE and a2[2] == a[0]:
                    H('RECSQRT', i, i + 1 + j)
                if f2 == 'mpfr_div' and len(a2) > 2 and a2[2] == a[0]:
                    H('DIV_BY_SQRT?', i, i + 1 + j)
        # log then div (log/log(b))
        if f in ('mpfr_log',) and len(a) >= 2:
            for j, (ln2, f2, a2) in enumerate(win):
                if f2 == 'mpfr_div' and len(a2) > 2 and a2[1] == a[0]:
                    H('LOG_DIV', i, i + 1 + j)
        if f == 'mpfr_const_log2':
            for j, (ln2, f2, a2) in enumerate(win):
                if f2 == 'mpfr_div' and len(a2) > 2 and a2[2] == a[0]:
                    H('DIV_CONSTLOG2', i, i + 1 + j)
        # log of a constant 2/10
        if f == 'mpfr_log' and len(a) >= 2:
            # previous set_ui(t,2|10)
            for (ln0, f0, a0) in cs[max(0, i - W):i]:
                if f0 in ('mpfr_set_ui', 'mpfr_set_si', 'mpfr_set_d') and a0 and a0[0] == a[1] and len(a0) > 1 and a0[1] in ('2', '10', '2.0', '10.0', '2UL', '10UL'):
                    H('LOG_OF_CONST_%s' % a0[1], i)
        # exp then sub_ui 1
        if f == 'mpfr_exp' and len(a) >= 2:
            for j, (ln2, f2, a2) in enumerate(win):
                if f2 in ('mpfr_sub_ui', 'mpfr_sub_si', 'mpfr_add_si') and len(a2) > 2 and a2[1] == a[0] and a2[2] in ('1', '-1'):
                    H('EXPM1', i, i + 1 + j)
                if f2 == 'mpfr_ui_div' and len(a2) > 2 and a2[1] in ONE and a2[2] == a[0]:
                    H('RECIP_EXP', i, i + 1 + j)
        # add_ui 1 then log
        if f in ('mpfr_add_ui', 'mpfr_add_si') and len(a) > 2 and a[2] == '1':
            for j, (ln2, f2, a2) in enumerate(win):
                if f2 == 'mpfr_log' and len(a2) > 1 and a2[1] == a[0]:
                    H('LOG1P', i, i + 1 + j)
        if f == 'mpfr_ui_sub' and len(a) > 2 and a[1] in ONE:
            for j, (ln2, f2, a2) in enumerate(win):
                if f2 == 'mpfr_log' and len(a2) > 1 and a2[1] == a[0]:
                    H('LOG1P(-x)', i, i + 1 + j)
        # pow: record, and whether exponent set from constant
        if f == 'mpfr_pow' and len(a) > 2:
            tag = 'POW'
            for (ln0, f0, a0) in cs[max(0, i - W):i]:
                if f0 in ('mpfr_set_ui', 'mpfr_set_si', 'mpfr_set_d', 'mpfr_set_str') and a0 and a0[0] == a[2]:
                    tag = 'POW_EXP_SET_%s(%s)' % (f0[5:], a0[1] if len(a0) > 1 else '?')
                if f0 in ('mpfr_set_ui', 'mpfr_set_si', 'mpfr_set_d') and a0 and a0[0] == a[1]:
                    tag = 'POW_BASE_SET_%s(%s)' % (f0[5:], a0[1] if len(a0) > 1 else '?')
            H(tag, i)
        # set_ui/si then arith with that temp
        if f in ('mpfr_set_ui', 'mpfr_set_si', 'mpfr_set_z') and len(a) >= 2:
            for j, (ln2, f2, a2) in enumerate(win):
                if f2 in ('mpfr_mul', 'mpfr_div', 'mpfr_add', 'mpfr_sub') and len(a2) > 2 and a[0] in (a2[1], a2[2]) and a2[0] != a[0]:
                    if f2 == 'mpfr_div' and a2[1] == a[0] and a[1] in ONE:
                        H('ONE_DIV->ui_div', i, i + 1 + j)
                    else:
                        H('SETINT_%s->%s_%s' % (f[9:], f2[5:], f[9:]), i, i + 1 + j)
                    break
                if a2 and a2[0] == a[0]:
                    break
        # hypot: sqrt of sum of squares
        if f == 'mpfr_sqrt' and len(a) >= 2:
            prev = cs[max(0, i - W):i]
            adds = [p for p in prev if p[1] == 'mpfr_add' and p[2] and p[2][0] == a[1]]
            sq = [p for p in prev if p[1] in ('mpfr_sqr',) or (p[1] == 'mpfr_mul' and len(p[2]) > 2 and p[2][1] == p[2][2])]
            if adds and len(sq) >= 2:
                H('HYPOT', i)
        # fmma: mul, mul, add
        if f == 'mpfr_add' and len(a) > 2 or f == 'mpfr_sub' and len(a) > 2:
            prev = cs[max(0, i - 4):i]
            muls = [p for p in prev if p[1] == 'mpfr_mul' and p[2] and p[2][0] in (a[1], a[2])]
            if len(muls) >= 2 and {muls[-1][2][0], muls[-2][2][0]} == {a[1], a[2]}:
                H('FMMA' if f == 'mpfr_add' else 'FMMS', i)
        # sub then sgn/cmp_ui 0
        if f == 'mpfr_sub' and len(a) > 2:
            for j, (ln2, f2, a2) in enumerate(win[:3]):
                if f2 in ('mpfr_sgn', 'mpfr_zero_p', 'mpfr_cmp_ui', 'mpfr_cmp_si', 'mpfr_cmp_d') and a2 and a2[0] == a[0] and (f2 in ('mpfr_sgn', 'mpfr_zero_p') or (len(a2) > 1 and a2[1] in ('0', '0.0'))):
                    H('SUB_SGN->cmp', i, i + 1 + j)
        # tan from sin/cos
        if f == 'mpfr_div' and len(a) > 2:
            prev = cs[max(0, i - W):i]
            s = [p for p in prev if p[1] in ('mpfr_sin', 'mpfr_sin_cos') and p[2] and p[2][0] == a[1]]
            c = [p for p in prev if (p[1] == 'mpfr_cos' and p[2] and p[2][0] == a[2]) or (p[1] == 'mpfr_sin_cos' and len(p[2]) > 1 and p[2][1] == a[2])]
            if s and c:
                H('TAN', i)
        # atan(y/x)
        if f == 'mpfr_atan' and len(a) >= 2:
            prev = cs[max(0, i - 3):i]
            if any(p[1] == 'mpfr_div' and p[2] and p[2][0] == a[1] for p in prev):
                H('ATAN_DIV->atan2', i)
        # exp(y*log x)
        if f == 'mpfr_exp' and len(a) >= 2:
            prev = cs[max(0, i - 4):i]
            if any(p[1] == 'mpfr_mul' for p in prev) and any(p[1] == 'mpfr_log' for p in prev):
                H('EXP_MUL_LOG->pow', i)
        # rootn/root with 2 or 3
        if f in ('mpfr_rootn_ui', 'mpfr_root', 'mpfr_rootn_si') and len(a) > 2 and a[2] in ('2', '3'):
            H('ROOT%s' % a[2], i)
        if f == 'mpfr_gamma':
            H('GAMMA', i)
        # const_pi / const_log2 : record (loop check done by caller)
        if f in ('mpfr_const_pi', 'mpfr_const_log2', 'mpfr_const_euler', 'mpfr_const_catalan'):
            H('CONST_' + f[11:], i)
        # abs
        if f == 'mpfr_abs':
            H('ABS', i)
        # mul by 2^k via set_d(0.5) etc.
        if f in ('mpfr_set_d', 'mpfr_set_ui', 'mpfr_set_si', 'mpfr_set_str') and len(a) > 1 and a[1] in ('0.5', '2', '2.0', '0.25', '4', '"0.5"', '8', '16', '1024'):
            for j, (ln2, f2, a2) in enumerate(win):
                if f2 in ('mpfr_mul', 'mpfr_div') and len(a2) > 2 and a[0] in (a2[1], a2[2]):
                    H('POW2CONST_%s' % f2[5:], i, i + 1 + j)
                    break
        if f in ('mpfr_mul_ui', 'mpfr_div_ui', 'mpfr_mul_si', 'mpfr_div_si') and len(a) > 2 and a[2] in ('2', '4', '8', '16', '2UL', '4UL'):
            H('POW2_%s(already fast in MPFR)' % f[5:], i)
    return hits

def main():
    allhits = []
    for root in sys.argv[1:]:
        for dp, dn, fn in os.walk(root):
            if '/.git' in dp:
                continue
            for n in fn:
                if n.endswith(EXT):
                    allhits += scan_file(os.path.join(dp, n))
    cnt = collections.Counter(h[0] for h in allhits)
    for tag, n in sorted(cnt.items(), key=lambda x: -x[1]):
        print('## %s  (%d)' % (tag, n))
        for h in [h for h in allhits if h[0] == tag][:60]:
            print('   %s:%d%s' % (h[1], h[2], '' if h[3] == h[2] else '-%d' % h[3]))

main()
