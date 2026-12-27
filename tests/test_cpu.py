"""Small deterministic CPU checks. No compiler, CUDA runtime, worker or external inputs."""
from collections import deque
from hashlib import sha256
from pathlib import Path
from random import Random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SW = 'CMFD_CTA_CYCLIC'
REF = '46a1d88a3449f470abe7c5aa615c53441ad6e1a232ad13461368d5981a35c6b9'
N, Q, R, P = 4096, 2**24, 2**32, 2130706433
LIMIT = N * 125 * 128
WSTEP, XSTEP = 8192, 16384
BATCHES = (1, 4, 8)


def source():
    ref = (ROOT / 'reference.cu').read_bytes()
    cu = (ROOT / 'candidate.cu').read_bytes()
    assert sha256(ref).hexdigest() == REF
    a, b = ref.decode(), cu.decode()
    patch = (ROOT / 'candidate.patch').read_bytes()
    lines = a.splitlines(True)
    hunks = re.split(r'^@@ -(\d+),(\d+) \+(\d+),(\d+) @@\n', patch.decode(), flags=re.M)
    assert hunks[0] == '--- reference.cu\n+++ candidate.cu\n' and len(hunks) == 11
    for i in (6, 1):  # Apply the two insertion-only hunks from the bottom up.
        p, old, q, new = map(int, hunks[i:i+4])
        hunk = hunks[i+4].splitlines(True)
        assert all(line[0] in ' +' for line in hunk) and len(hunk) == new
        assert lines[p-1:p-1+old] == [line[1:] for line in hunk if line[0] == ' ']
        assert q == p + (int(hunks[4])-int(hunks[2]) if i == 6 else 0)
        lines[p-1:p-1+old] = [line[1:] for line in hunk]
    assert ''.join(lines).encode() == cu
    # Resolve ONLY the new directives. Leave every previous conditional verbatim.
    header = f'''#ifndef {SW}
#define {SW} 0
#endif
#if {SW} != 0 && {SW} != 1
#error "{SW} must be 0 or 1"
#endif
#if {SW} && !CMFD_X_PANELS
#error "{SW} requires XPanels and its Fold24 checks"
#endif
'''
    assert b.count(header) == 1
    rest = b.replace(header, '')
    branch = re.compile(r'^#if CMFD_CTA_CYCLIC\n(.*?)(?:^#else\n(.*?))?^#endif\n',
                        re.M | re.S)
    assert len(branch.findall(rest)) == 2
    for setting in (None, 0):
        flag = int(header.splitlines()[1].split()[-1]) if setting is None else setting
        assert flag == 0
        assert branch.sub(lambda m: m[2] or '', rest).encode() == ref
    on = branch.sub(lambda m: m[1], rest)
    assert SW not in on
    kernel = on.split('__global__ void folded_gemm(')[1].split('static void launch_fold')[0]
    assert 'folded_gemm<<<dim3(N/H,cols/64),256,fold_bytes>>>' in on
    before, changes = kernel.split(' const unsigned half_y=')
    decl, body = (' const unsigned half_y=' + changes).split(' FoldMma::IteratorA ia(')
    assert 'static_assert(N/H==32 && N/K==64 && M==128 && Bytes==8192 && xpanel::stride==16384,' in before
    match = re.fullmatch(
        r'params_a,weights,cutlass::MatrixCoord\(N,N\),tid,cutlass::MatrixCoord\(r0,0\)\);\n'
        r' FoldMma::IteratorB ib\(x,tid,c0,cols\);\n // [^\n]+\n'
        r' ia.add_tile_offset\(\{(\w+),(\w+)\}\);\n ib.add_tile_offset\(\{(\w+),(\w+)\}\);\n',
        body.split(' FoldMma mma(')[0])
    assert match and match.groups() == ('0', 'k0', 'k0', '0')
    assert on.split(' FoldMma mma(')[1] == a.split(' FoldMma mma(')[1]
    assignments = []
    for line in decl.splitlines():
        terms = re.fullmatch(r' const (?:int|unsigned) (.+);', line)[1]
        for term in terms.split(','):
            name, expr = term.split('=')
            assignments.append((name, expr))
    assert [n for n, _ in assignments] == ['half_y', 't', 'g', 'i', 'r0', 'c0', 'k0']
    print('source PASS reference', REF)
    print('candidate', sha256(cu).hexdigest(), 'patch', sha256(patch).hexdigest())
    print('patch exact, default and explicit 0 source projections byte-identical, guards present')

    def launch(x, y, height):
        env = {'blockIdx.x': x, 'blockIdx.y': y, 'gridDim.y': height, 'H': 128, '0': 0}
        for name, expr in assignments:
            env[name] = integer(expr, env)
        ar, ac, br, bc = (env[v] for v in match.groups())
        assert ar == bc == 0
        return env['r0'], env['c0'], ac, br
    return launch


def integer(expr, env):
    """Interpret just the nonnegative integer subset used by the new coordinates."""
    tokens = re.findall(r'[\w.]+|\S', expr)
    precedence = {'&': 1, '+': 2, '-': 2, '*': 3, '/': 3, '%': 3}

    def read(level):
        token = tokens.pop(0)
        if token == '(':
            a = read(1)
            assert tokens.pop(0) == ')'
        else:
            a = int(token) if token.isdigit() else env[token]
        while tokens and precedence.get(tokens[0], 0) >= level:
            op = tokens.pop(0)
            b = read(precedence[op] + 1)
            if op == '+': a += b
            elif op == '-': a -= b
            elif op == '/': a //= b
            elif op == '%': a %= b
            elif op == '*': a *= b
            elif op == '&': a &= b
            assert 0 <= a < 2**31
        return a

    result = read(1)
    assert not tokens
    return result


def vectors():
    # Factor the invariant 16-byte vector coverage out of the grid enumeration.
    # Warp-raked 4x8 lanes. Compare iterator stepping to packed tensor coordinates.
    for count, stride in ((2, WSTEP), (4, XSTEP)):
        local = []
        for tid in range(256):
            warp, lane = divmod(tid, 32)
            start = (8*count*warp + lane//4)*64 + 16*(lane % 4)
            for j in range(count):
                off = start + j*512
                strip, k = divmod(off, 64)
                assert (strip, k) == (warp*8*count + 8*j + lane//4, lane%4*16)
                local.append(off)
        assert sorted(local) == list(range(0, stride, 16))
        mask = stride*64 - 1
        for tile in range(64):
            for v in local:
                pos = (v + stride*tile) & mask
                assert pos % 16 == 0 and pos + 16 <= stride*64
                assert (pos + stride) & mask == ((tile+1)%64)*stride + v
        print('vectors PASS stride', stride, 'vectors/chunk', len(local), 'all 64 starts and advances')


def pipeline(row, col, aw, bx, expected):
    # W origin.column=0, X first=col. Rotate their offsets, never their bases.
    wbase, xbase = row*N, col*4*N
    w, x = (aw*WSTEP) & 0x7ffff, (bx*XSTEP) & 0xfffff
    stages = [None]*5
    remain, write, read = 64, 0, 0
    enabled, valid_count = True, 4
    consumed = []
    wraps = 0

    def issue(j):
        nonlocal w, x, write, remain, enabled, valid_count, wraps
        k = expected[j % 64]
        assert write == j % 5
        assert wbase+w == ((row//128)*64+k)*WSTEP
        assert xbase+x == ((col//64)*64+k)*XSTEP
        assert 0 <= w <= 2**19-WSTEP and 0 <= x <= 2**20-XSTEP
        assert enabled == (j < 64) and valid_count == (4 if j < 64 else 0)
        # A masked fetch never supplies a useful stage.
        stages[write] = (j, w//WSTEP, x//XSTEP) if enabled else None
        write = (write+1) % 5
        w, x = (w+WSTEP) & 0x7ffff, (x+XSTEP) & 0xfffff
        wraps += int(w == 0)
        assert (w == 0) == (x == 0)
        remain -= 1
        if remain == 0:
            enabled, valid_count = False, 0

    for j in range(4):
        issue(j)
    assert remain == 60
    while remain > -4:
        n = len(consumed)
        assert read == n % 5 and write != read
        assert stages[read] == (n, expected[n], expected[n])
        consumed.append(stages[read][1])
        issue(n+4)
        read = (read+1) % 5
    assert wraps == 1 and consumed == list(expected)
    assert sorted(2*k+h for k in consumed for h in (0, 1)) == list(range(128))
    return tuple(consumed)


def schedule(launch, batch):
    # Inverse enumeration, building groups by row band then column pair.
    # Rotate the previous traversal by moving its last 24 chunks to the front.
    order = deque(range(64))
    oracle = {}
    for band in range(0, 32, 4):
        for pair in range(0, 2*batch, 2):
            for slab in (pair, pair+1):
                for tile in range(band, band+4):
                    oracle[len(oracle)] = (tile, slab, tuple(order))
            order.rotate(24)
    seen, rotations = set(), {}
    for y in range(2*batch):
        for x in range(32):
            row, col, aw, bx = launch(x, y, 2*batch)
            tile, slab, order = oracle[32*y+x]
            assert (row, col, aw, bx) == (128*tile, 64*slab, order[0], order[0])
            assert (tile, slab) not in seen
            seen.add((tile, slab))
            rotations[aw] = pipeline(row, col, aw, bx, order)
    assert seen == {(r, c) for r in range(32) for c in range(2*batch)}
    assert sorted(rotations) == list(range(0, 64, 8))
    size = len(seen)
    print(f'B{batch} PASS {size} CTAs, {4*size} prime + {60*size} real refills = '
          f'{64*size} valid, {4*size} masked, {size} wraps, {128*size} K32 halves')
    return seen, rotations


def signed(word, bits):
    return (word + 2**(bits-1)) % 2**bits - 2**(bits-1)


def reduce32(t):
    assert abs(t) < 2**31*P
    m = signed(t * 0x81000001, 32)
    value = (t >> 32) - (m*P >> 32)
    assert -P < value < P and (value*R - t) % P == 0
    return value


def fold(ys):
    t = 256*ys[0] + 65536*ys[1] + Q*ys[2]
    return ys[3] + (t >> 32) - (signed(t, 32)*P >> 32)


def finish(f, u):
    a = f - 127*u
    assert abs(a) < P
    b = reduce32(a*a)
    c = reduce32(b*a)
    v = reduce32(c*821747401)
    return v + (P if v < 0 else 0)


def oracle(ys, u):
    z = sum(y*256**d for d, y in enumerate(ys))
    centered = (z+Q//2) % Q - Q//2
    exact, remainder = divmod(z-centered*P, Q)
    assert remainder == 0
    return exact, pow(z+u, 3, P)


def digits(v):
    ds = []
    for _ in range(4):
        d = (v+128) % 256 - 128
        ds.append(d)
        v = (v-d)//256
    assert v == 0
    return ds


def arithmetic(rotations):
    assert pow(Q*R, 3, P) == 821747401
    rng = Random(87124)
    samples = []
    # Synthetic signed plane stress may exceed the set of canonical X encodings.
    for sign in (-1, 1):
        samples.append(([sign*125]*N, [[-128]*4]*N, None))
        samples.append(([sign*125]*N, [[127, -128, 127, -128]]*N, None))
        samples.append(([sign*125*(-1)**k for k in range(N)],
                        [[127, -128, 0, 1] if k%2 else [-128, 127, -1, 0] for k in range(N)], None))
        # Two nonzero weights give z exactly +/-2^23 with canonical input.
        samples.append(([sign*125, sign*3]+[0]*(N-2), [[0, 0, 1, 0]]*N, sign*Q//2))
    special = [0, 1, 127, 128, 255, 256, 32767, 32768, P-2, P-1]
    for values in ([special[k % len(special)] for k in range(N)],
                   [rng.randrange(P) for _ in range(N)]):
        weights = [rng.randint(-125, 125) for _ in range(N)]
        samples.append((weights, [digits(v) for v in values], sum(w*v for w, v in zip(weights, values))))
    for weights, planes, exact in samples:
        natural = [sum(w*ds[d] for w, ds in zip(weights, planes)) for d in range(4)]
        if exact is not None:
            assert sum(y*256**d for d, y in enumerate(natural)) == exact
        for chunks in rotations.values():
            ys = [0]*4
            for chunk in chunks:
                for half in (0, 32):
                    start = 64*chunk + half
                    for k in range(start, start+32):
                        for d in range(4):
                            ys[d] += weights[k]*planes[k][d]
                    assert max(map(abs, ys)) <= LIMIT
            assert ys == natural
            for mask in (0, 1, 127, 128, 255, 5100):
                f = fold(ys)
                assert (f, finish(f, mask)) == oracle(natural, mask)
    print(f'dots PASS {len(samples)} sets x {len(rotations)} rotations x 4 signed planes, '
          'K=4096, extrema, alternating, canonical, ties')
    cases = [(s*LIMIT,)*4 for s in (-1, 1)]
    for sign in (-1, 1):
        for delta in (-1, 0, 1):
            for high in (-LIMIT, 0, LIMIT):
                cases.append((sign*Q//2+delta, 0, 0, high))
    cases += [tuple(rng.randint(-LIMIT, LIMIT) for _ in range(4)) for _ in range(256)]
    for mask in range(5101):
        ys = cases[mask % len(cases)]
        f = fold(ys)
        assert (f, finish(f, mask)) == oracle(ys, mask)
    print('Fold24 PASS 5101 masks, exact signed representatives, reduction and canonical cubes')


def residue(r, c, cols):
    return (r & ~7)*cols + (c & ~15)*8 + (r & 7)*16 + (c & 15)


def x_at(r, c, d):
    p = (c&48)*4 + d*16 + (c&2)*4 + ((c&12)>>1) + (c&1)
    return (c>>6)*2**20 + (r>>6)*16384 + p*64 + (r&63)


def decode_x(index):
    strip, low = divmod(index, 64)
    panel, p = divmod(strip, 256)
    slab, high = divmod(panel, 64)
    col = 64*slab + 16*(p//64) + 4*(p//2%4) + 2*(p//8%2) + p%2
    return 64*high+low, col, p//16%4


def slot(r, c):
    q = r >> 2
    return 128*q + 32*(c&3) + 4*((c>>2) ^ (q&7)) + (r&3)


def transpose(values):
    h = 0x80808080
    a, b, c, d = [((v+h) ^ h) for v in values]
    lo, hi = 0x00ff00ff, 0xff00ff00
    t0, t1 = (a&lo) | ((b&lo)<<8), ((a>>8)&lo) | (b&hi)
    t2, t3 = (c&lo) | ((d&lo)<<8), ((c>>8)&lo) | (d&hi)
    return [(t0&65535) | ((t2&65535)<<16), (t1&65535) | ((t3&65535)<<16),
            (t0>>16) | (t2&0xffff0000), (t1>>16) | (t3&0xffff0000)]


def owners():
    # Compare fold_lane indices and store positions against m16n8 register ownership.
    cells = set()
    for tid in range(256):
        warp, lane = divmod(tid, 32)
        regs = set()
        for m in range(4):
            for h in range(2):
                r = 64*(warp&1) + (lane>>2) + 16*m + 8*h
                c = 16*(warp>>1) + 4*(lane&3)
                for j in range(4):
                    for digit in range(4):
                        index = 4*(4*(j//2)+m) + 2*h + j%2 + 32*digit
                        regs.add(index)
                        inst, elem = divmod(index, 4)
                        n, mi = divmod(inst, 4)
                        rr = warp%2*64 + mi*16 + lane//4 + elem//2*8
                        p = warp//2*64 + n*8 + lane%4*2 + elem%2
                        assert decode_x(p*64+rr%64)[1:] == (c+j, digit) and rr == r
                    cells.add((r, c+j))
        # Every thread has the same 128-index enumeration.
        assert regs == set(range(128))
    assert len(cells) == 8192
    print('owners PASS all 256 threads, 128 accumulators/thread, 8192 local outputs')
    return sorted(cells)


def placement(batch, tiles, cells):
    cols = batch*128
    # The 128 within-block word positions repeat at every aligned block origin.
    blocks = set()
    for tile, slab in tiles:
        for r in range(tile*128, tile*128+128, 8):
            for c in range(slab*64, slab*64+64, 16):
                pos = residue(r, c, cols)
                expect = ((r//8)*(cols//16) + c//16)*128
                assert pos == expect and 0 <= pos <= N*cols-128
                blocks.add(pos)
    assert len(blocks)*128 == N*cols
    for r, c in cells:
        assert residue(r, c//4*4, cols)+c%4 == ((r//8)*(cols//16)+c//16)*128+r%8*16+c%16
    # Factor out low six row bits. Check all packed strips against inverse.
    for c in range(cols):
        for r in range(0, N, 64):
            for d in range(4):
                at = x_at(r, c, d)
                assert 0 <= at <= 4*N*cols-64 and decode_x(at) == (r, c, d)
    print(f'B{batch} placement PASS {len(blocks)} residue blocks x 128 words, {cols*256} X strips')


def consumer(batch, tile, slab, cells):
    # One entire producer tile, both consumer blocks. Direct expected mask uses
    # the unsplit 19-bit selector. Compare via physical addresses, including carries.
    cols, r0, c0 = batch*128, tile*128, slab*64
    rng = Random(29+slab)
    coeff = [rng.randrange(256) for _ in range(20)]
    def bits(v, start, count):
        return sum(coeff[start+i] for i in range(count) if (v>>i)&1)
    table = [coeff[0]+bits(i, 1, 7) for i in range(128)]
    table += [bits(i, start, 6) for start in (8, 14) for i in range(64)]
    y, expected = {}, {}
    for rr, cc in cells:
        r, c = r0+rr, c0+cc
        ys = [rng.randint(-LIMIT, LIMIT) for _ in range(4)]
        u = coeff[0]+bits((c%128)+128*r, 1, 19)
        f, v = oracle(ys, u)
        addr = residue(r, c-cc%4, cols)+cc%4
        assert addr not in y and fold(ys) == f
        y[addr] = f
        expected[c*N+r] = v
    for result_present in (True, False):
        result, packed = {}, {}
        for start in (c0, c0+32):
            shared = [None]*4096
            for task in range(1024):
                rr, g = divmod(task, 8)
                r, c = r0+rr, start+4*g
                rm = table[128+r%64]+table[192+r//64]
                src = residue(r, c, cols)
                for j in range(4):
                    s = slot(rr, 4*g+j)
                    assert shared[s] is None
                    shared[s] = finish(y[src+j], rm+table[c%128+j])
            for task in range(1024):
                cl, q = (task>>6)*2+((task>>4)&1), (task&15)+((task&32)>>1)
                r, c = r0+4*q, start+cl
                s = slot(4*q, cl)
                values = shared[s:s+4]
                assert s%4 == 0 and len(values) == 4
                if result_present:
                    for j, v in enumerate(values):
                        result[r+c*N+j] = v
                for d, word in enumerate(transpose(values)):
                    pos = x_at(r, c, 0)+1024*d
                    assert pos%4 == 0
                    for j, byte in enumerate(word.to_bytes(4, 'little')):
                        row, col, digit = decode_x(pos+j)
                        packed.setdefault(col*N+row, [None]*4)[digit] = signed(byte, 8)
        assert result == (expected if result_present else {})
        assert len(packed) == len(expected)
        for key, v in expected.items():
            assert packed[key] == digits(v)


def main():
    if not __debug__:
        raise SystemExit('Run without -O')
    print('Python', sys.version.split()[0])
    launch = source()
    vectors()
    cells = owners()
    for batch in BATCHES:
        tiles, rotations = schedule(launch, batch)
        placement(batch, tiles, cells)
        # Include a CTA whose output changes both coordinates and whose K starts at 40.
        for x, y in ((0, 0), (12, 0), (31, 2*batch-1)):
            r, c, k0, _ = launch(x, y, 2*batch)
            if x == 12:
                assert r != x*128 and c != y*64 and k0 == 40
            consumer(batch, r//128, c//64, cells)
        print(f'B{batch} consumer PASS first, remapped and last tiles, 24576 cells, present and null')
    arithmetic(rotations)
    print('PASS CPU models and source checks only')


if __name__ == '__main__':
    main()
