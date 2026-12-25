import sys

sys.setrecursionlimit(10000)


def solve_one(universe, masks, restarts):
    full = (1 << universe) - 1
    masks = [m for m in masks if m]
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1

    taken = 0
    uncovered = full
    # Reductions: drop dominated sets, take essential sets, and drop
    # elements that are covered automatically whenever another element is.
    while uncovered:
        reduced = list({m & uncovered for m in masks if m & uncovered})
        reduced.sort(key=lambda m: -m.bit_count())
        kept = []
        for m in reduced:
            if not any(m | k == k for k in kept):
                kept.append(m)
        masks = kept

        elems = [e for e in range(universe) if (uncovered >> e) & 1]
        cols = {}
        for e in elems:
            col = 0
            bit = 1 << e
            for i, m in enumerate(masks):
                if m & bit:
                    col |= 1 << i
            cols[e] = col

        essential = -1
        for e in elems:
            col = cols[e]
            if col and not col & (col - 1):
                essential = col.bit_length() - 1
                break
        if essential >= 0:
            taken += 1
            uncovered &= ~masks[essential]
            continue

        redundant = 0
        for f in elems:
            col_f = cols[f]
            for e in elems:
                if e != f and cols[e] | col_f == col_f and (cols[e] != col_f or e < f):
                    redundant |= 1 << f
                    break
        if redundant:
            uncovered &= ~redundant
            continue
        break

    if not uncovered:
        return taken

    masks = [m & uncovered for m in masks if m & uncovered]
    max_size = max(m.bit_count() for m in masks)

    # Neighbourhood of an element: everything one set covering it can cover.
    neighbour = [0] * universe
    sets_by_elem = [[] for _ in range(universe)]
    for m in masks:
        mm = m
        while mm:
            lsb = mm & -mm
            e = lsb.bit_length() - 1
            neighbour[e] |= m
            sets_by_elem[e].append(m)
            mm ^= lsb

    def packing(u, strong=False):
        # Elements no single set covers two of: a lower bound on sets needed.
        count = 0
        while u:
            if strong:
                best_e = -1
                best_val = 1 << 30
                uu = u
                while uu:
                    lsb = uu & -uu
                    e = lsb.bit_length() - 1
                    val = (neighbour[e] & u).bit_count()
                    if val < best_val:
                        best_val = val
                        best_e = e
                        if val <= 1:
                            break
                    uu ^= lsb
                e = best_e
            else:
                e = (u & -u).bit_length() - 1
            count += 1
            u &= ~neighbour[e]
        return count

    def greedy(seed):
        # seed 0 is plain greedy; other seeds pick among near-best gains.
        u = uncovered
        count = 0
        state = seed
        while u:
            gains = [(m & u).bit_count() for m in masks]
            best = max(gains)
            if state:
                cands = [i for i, g in enumerate(gains) if g >= best - 1 and g]
                state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
                pick = cands[(state >> 33) % len(cands)]
            else:
                pick = gains.index(best)
            u &= ~masks[pick]
            count += 1
        return count

    lower = max(packing(uncovered, strong=True),
                -(-uncovered.bit_count() // max_size))
    upper = greedy(0)
    seed = 1
    while upper > lower and seed <= restarts:
        cand = greedy(seed * 2654435761 + 1)
        if cand < upper:
            upper = cand
        seed += 1
    if upper == lower:
        return taken + upper

    elem_order = sorted((e for e in range(universe) if (uncovered >> e) & 1),
                        key=lambda e: len(sets_by_elem[e]))
    memo = {}

    def dfs(u, depth):
        # Can u be covered with at most depth more sets?
        if not u:
            return True
        if depth <= 0:
            return False
        if memo.get(u, -1) >= depth:
            return False
        if depth == 1:
            ok = any(m & u == u for m in masks)
            if not ok:
                memo[u] = depth
            return ok
        pop = u.bit_count()
        if max_size * depth < pop or packing(u) > depth:
            memo[u] = depth
            return False
        # Branch on the rarest uncovered element: some set covering it
        # must be in every cover.
        for e in elem_order:
            if (u >> e) & 1:
                break
        cands = sorted(sets_by_elem[e], key=lambda m: -(m & u).bit_count())
        kept = []
        for m in cands:
            mu = m & u
            if not any(mu | (k & u) == (k & u) for k in kept):
                kept.append(m)
        for m in kept:
            if dfs(u & ~m, depth - 1):
                return True
        if memo.get(u, -1) < depth:
            memo[u] = depth
        return False

    for k in range(lower, upper):
        if dfs(uncovered, k):
            return taken + k
    return taken + upper


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    t = data[0]
    pos = 1
    restarts = max(20, min(200, 2000 // max(1, t)))
    answers = []
    for _ in range(t):
        if pos >= len(data):
            break
        universe, m = data[pos], data[pos + 1]
        pos += 2
        masks = []
        for _ in range(m):
            k = data[pos]
            pos += 1
            mask = 0
            for _ in range(k):
                mask |= 1 << data[pos]
                pos += 1
            masks.append(mask)
        answers.append(str(solve_one(universe, masks, restarts)))
    sys.stdout.write("\n".join(answers) + ("\n" if answers else ""))


if __name__ == "__main__":
    main()
