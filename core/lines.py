from itertools import product

SIZE = 4
CELL_COUNT = 64

def to_index(x, y, z):
    if any(v not in range(4) for v in (x, y, z)):
        raise ValueError("x, y, z must be in range 0..3")
    return z * 16 + y * 4 + x

def from_index(index):
    if index not in range(64):
        raise ValueError("index must be in range 0..63")
    z, rem = divmod(index, 16)
    y, x = divmod(rem, 4)
    return x, y, z

def generate_winning_lines():
    lines = set()
    for y, z in product(range(4), repeat=2):
        lines.add(tuple(to_index(x, y, z) for x in range(4)))
    for x, z in product(range(4), repeat=2):
        lines.add(tuple(to_index(x, y, z) for y in range(4)))
    for x, y in product(range(4), repeat=2):
        lines.add(tuple(to_index(x, y, z) for z in range(4)))

    for z in range(4):
        lines.add(tuple(to_index(i, i, z) for i in range(4)))
        lines.add(tuple(to_index(i, 3-i, z) for i in range(4)))
    for y in range(4):
        lines.add(tuple(to_index(i, y, i) for i in range(4)))
        lines.add(tuple(to_index(i, y, 3-i) for i in range(4)))
    for x in range(4):
        lines.add(tuple(to_index(x, i, i) for i in range(4)))
        lines.add(tuple(to_index(x, i, 3-i) for i in range(4)))

    for ry, rz in product((False, True), repeat=2):
        lines.add(tuple(to_index(x, 3-x if ry else x, 3-x if rz else x)
                        for x in range(4)))

    result = sorted(tuple(sorted(line)) for line in lines)
    if len(result) != 76:
        raise RuntimeError(f"Expected 76 unique lines, got {len(result)}")
    return result

WINNING_LINES = generate_winning_lines()

def build_lines_per_cell():
    mapping = [[] for _ in range(64)]
    for line_id, line in enumerate(WINNING_LINES):
        for cell in line:
            mapping[cell].append(line_id)
    return mapping

LINES_PER_CELL = build_lines_per_cell()
CELL_WEIGHTS = [len(ids) for ids in LINES_PER_CELL]
