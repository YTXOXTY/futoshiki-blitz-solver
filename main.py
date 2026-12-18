"""Futoshiki Blitz solver.

Each cell keeps a bitmask of its possible values. A work queue propagates
three deductions to a fixed point: a settled cell removes its value from
its row and column, an inequality trims the smaller cell below the larger
cell's maximum and the larger cell above the smaller cell's minimum, and
a hidden-single sweep over the rows and columns that changed assigns any
value that fits in only one cell of its unit. Search branches on the
unsettled cell with the fewest remaining values (MRV), copying the mask
list per branch. Layouts (peers, units, bound masks) are cached per grid
size across the batch.
"""
import os
import sys

sys.setrecursionlimit(10000)

POP = [bin(i).count("1") for i in range(256)]
_layouts = {}


def layout(n):
    got = _layouts.get(n)
    if got is not None:
        return got
    peers = []
    for r in range(n):
        for c in range(n):
            ps = [r * n + cc for cc in range(n) if cc != c]
            ps += [rr * n + c for rr in range(n) if rr != r]
            peers.append(tuple(ps))
    units = [tuple(r * n + c for c in range(n)) for r in range(n)]
    units += [tuple(r * n + c for r in range(n)) for c in range(n)]
    full = (1 << n) - 1
    keep_up = [full & (~((1 << m) - 1)) for m in range(n + 1)]
    keep_down = [((1 << (m - 1)) - 1) if m else 0 for m in range(n + 1)]
    got = (peers, units, full, keep_up, keep_down)
    _layouts[n] = got
    return got



def solve(n, grid, cons):
    peers, units, full, keep_up, keep_down = layout(n)
    up = [[] for _ in range(n * n)]    # cells that must exceed i
    down = [[] for _ in range(n * n)]  # cells that must stay below i
    for a, b in cons:
        up[a].append(b)
        down[b].append(a)

    def propagate(dom, stack):
        """Queue-driven deduction. Returns a bitmask of the units whose
        cells changed (rows 0..n-1, columns n..2n-1), or -1 on a
        contradiction."""
        touched = 0
        for i in stack:
            touched |= (1 << (i // n)) | (1 << (n + i % n))
        while stack:
            i = stack.pop()
            d = dom[i]
            if d == 0:
                return -1
            if d & (d - 1) == 0:
                for p in peers[i]:
                    dp = dom[p]
                    if dp & d:
                        nd = dp & ~d
                        if nd == 0:
                            return -1
                        dom[p] = nd
                        touched |= (1 << (p // n)) | (1 << (n + p % n))
                        stack.append(p)
            ui = up[i]
            if ui:
                keep = keep_up[(d & -d).bit_length()]
                for j in ui:
                    dj = dom[j]
                    nd = dj & keep
                    if nd != dj:
                        if nd == 0:
                            return -1
                        dom[j] = nd
                        touched |= (1 << (j // n)) | (1 << (n + j % n))
                        stack.append(j)
            di = down[i]
            if di:
                keep = keep_down[d.bit_length()]
                for j in di:
                    dj = dom[j]
                    nd = dj & keep
                    if nd != dj:
                        if nd == 0:
                            return -1
                        dom[j] = nd
                        touched |= (1 << (j // n)) | (1 << (n + j % n))
                        stack.append(j)
        return touched

    def sweep(dom, unit_mask):
        """Hidden singles in the given units. Returns the cells assigned,
        or None if some value fits nowhere in a unit."""
        stack = []
        m = unit_mask
        while m:
            bit = m & -m
            m ^= bit
            unit = units[bit.bit_length() - 1]
            once = 0
            twice = 0
            for i in unit:
                d = dom[i]
                twice |= once & d
                once |= d
            if once != full:
                return None
            singles = once & ~twice
            while singles:
                b = singles & -singles
                singles ^= b
                for i in unit:
                    if dom[i] & b:
                        if dom[i] != b:
                            dom[i] = b
                            stack.append(i)
                        break
        return stack


    def search(dom, unit_mask):
        while True:
            st = sweep(dom, unit_mask)
            if st is None:
                return None
            if not st:
                break
            unit_mask = propagate(dom, st)
            if unit_mask < 0:
                return None
        best = -1
        bestc = 99
        for i in range(n * n):
            c = POP[dom[i]]
            if 1 < c < bestc:
                bestc = c
                best = i
                if c == 2:
                    break
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            nd = dom[:]
            nd[best] = bit
            t = propagate(nd, [best])
            if t >= 0:
                r = search(nd, t)
                if r is not None:
                    return r
        return None

    dom = [full] * (n * n)
    queue = []
    for i, v in enumerate(grid):
        if v:
            dom[i] = 1 << (v - 1)
            queue.append(i)
    for a, b in cons:
        queue.append(a)
        queue.append(b)
    if propagate(dom, queue) < 0:
        return None
    return search(dom, (1 << (2 * n)) - 1)


def main():
    names = []
    if os.path.isdir("/input"):
        names = [f for f in os.listdir("/input") if f.endswith(".in")]
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
    else:
        name = None
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    pos = 1
    out = []
    for _ in range(nums[0]):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        grid = nums[pos:pos + n * n]
        pos += n * n
        cons = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            cons.append((r1 * n + c1, r2 * n + c2))
        dom = solve(n, grid, cons)
        vals = [d.bit_length() for d in dom]
        for r in range(n):
            out.append(" ".join(map(str, vals[r * n:(r + 1) * n])))
    text = "\n".join(out) + "\n"
    if name is not None:
        os.makedirs("/output", exist_ok=True)
        with open("/output/" + name[:-3] + ".out", "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
