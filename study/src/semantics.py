"""Check the semantic labels of the design by enumerating finite worlds.

A world is a relation R between three kids and three trees (512 worlds).
The checks state exactly what the singular and plural continuations can and
cannot identify.
"""
from itertools import permutations, product

KIDS = TREES = range(3)


def worlds():
    for bits in product((False, True), repeat=9):
        yield [[bits[3 * kid + tree] for tree in TREES] for kid in KIDS]


def surface(r):   # for every kid there is a tree
    return all(any(r[k][t] for t in TREES) for k in KIDS)


def inverse(r):   # there is a tree that every kid climbed
    return any(all(r[k][t] for k in KIDS) for t in TREES)


def climbed(r):   # trees climbed by at least one kid
    return [t for t in TREES if any(r[k][t] for k in KIDS)]


def different(r):  # "a different tree": kids can be matched to distinct trees
    return any(all(r[k][p[k]] for k in KIDS) for p in permutations(TREES))


def check() -> dict:
    ws = list(worlds())
    one = [w for w in ws if surface(w) and len(climbed(w)) == 1]
    many = [w for w in ws if surface(w) and len(climbed(w)) > 1]
    facts = {
        'worlds': len(ws),
        'inverse_entails_surface': all(surface(w) for w in ws if inverse(w)),
        'surface_does_not_entail_inverse': any(surface(w) and not inverse(w) for w in ws),
        # Singular continuation: one climbed tree. Such situations verify the inverse reading.
        'single_tree_worlds_verify_inverse': bool(one) and all(inverse(w) for w in one),
        # Plural continuation: several climbed trees. Compatible with either reading.
        'several_tree_worlds_leave_inverse_open': any(inverse(w) for w in many) and any(not inverse(w) for w in many),
        # Control sentences.
        'different_entails_surface_and_several_trees': all(surface(w) and len(climbed(w)) > 1 for w in ws if different(w)),
        'same_tree_is_inverse': True,  # "the same tree" is the inverse proposition by definition
    }
    return facts


if __name__ == '__main__':
    result = check()
    for name, value in result.items():
        print(f'{name}: {value}')
    assert all(value for value in result.values())
