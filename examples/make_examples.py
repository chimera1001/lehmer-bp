#!/usr/bin/env python3
"""make_examples.py — the three example instances of the repository (our own data, fixed seeds; CSP format: n, c, then "weight demand").

  example1.txt  60 items in 20 full bins of capacity 1000 (one item above c/2 and two below in every bin), shuffled: W = 20 c, so the
                optimum is L1 = 20 and only a perfect packing attains it (sigma = 0 once a 21-bin packing is known).
  example2.txt  the same construction with 8 bins (24 items), then one small weight raised and another lowered by the same amount
                until no perfect packing exists (checked by an exact search here): W = 8 c, the optimum is L1 + 1 = 9.
  example3.txt  90 items with weights uniform in [220, 520] and capacity 1000 (a random instance; the root column generation's
                certified bound decides it).

python3 examples/make_examples.py writes the three files next to this script; the expected outputs are examples/*.expected.
"""
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))


def write(name, c, items):
    cnt = {}
    for w in items:
        cnt[w] = cnt.get(w, 0) + 1
    with open(os.path.join(HERE, name), 'w') as f:
        f.write(f'{len(cnt)}\n{c}\n')
        for w in sorted(cnt, reverse=True):
            f.write(f'{w} {cnt[w]}\n')


def triplets(rng, L, c):
    bins = []
    for _ in range(L):
        big = rng.randint(c // 2 + 1, int(0.8 * c))
        rest = c - big
        a = rng.randint(1, rest - 1)
        bins.append([big, a, rest - a])
    return bins


def perfect(items, c):
    """True if the items can be partitioned into full bins of capacity c (exact depth-first search, largest item first)"""
    items = sorted(items, reverse=True)
    used = [False] * len(items)

    def fill(k, room, start):   # complete the current bin (room left), items from index start, then the next bin
        if room == 0:
            return nextbin()
        prev = None
        for i in range(start, len(items)):
            if not used[i] and items[i] <= room and items[i] != prev:
                used[i] = True
                if fill(k, room - items[i], i + 1):
                    return True
                used[i] = False
                prev = items[i]
        return False

    def nextbin():
        for i in range(len(items)):
            if not used[i]:
                used[i] = True
                ok = fill(i, c - items[i], i + 1)
                used[i] = False
                return ok
        return True

    return nextbin()


def main():
    c = 1000
    rng = random.Random(2026)
    bins = triplets(rng, 20, c)
    items = [w for b in bins for w in b]
    write('example1.txt', c, items)
    # example2: 8 triplets; move weight between two small items of different bins until no perfect packing exists
    rng2 = random.Random(7)
    bins2 = triplets(rng2, 8, c)
    for _ in range(100000):
        b1, b2 = rng2.sample(range(8), 2)
        i, j = rng2.choice([1, 2]), rng2.choice([1, 2])
        delta = rng2.randint(1, 60)
        cand = [list(b) for b in bins2]
        if cand[b2][j] - delta < 1 or cand[b1][i] + delta >= c // 2:
            continue
        cand[b1][i] += delta
        cand[b2][j] -= delta
        flat = [w for b in cand for w in b]
        if not perfect(flat, c):
            write('example2.txt', c, flat)
            break
    else:
        raise SystemExit('example2: no modification found')
    rng3 = random.Random(1)
    write('example3.txt', c, [rng3.randint(220, 520) for _ in range(90)])


if __name__ == '__main__':
    main()
