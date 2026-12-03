"""Check frozen marked pencils, tangents, and inverse minors over F_101."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

P = 101


def rank(values):
    """Compute rank by exact modular row elimination."""
    matrix = values.copy() % P
    current_row = 0
    for column in range(matrix.shape[1]):
        pivots = np.flatnonzero(matrix[current_row:, column])
        if not pivots.size:
            continue
        pivot = current_row + pivots[0]
        matrix[[current_row, pivot]] = matrix[[pivot, current_row]]
        row = matrix[current_row]
        row[:] = row * pow(int(row[column]), -1, P) % P
        lower = matrix[current_row + 1:]
        lower[:] = (lower - lower[:, column, None] * row) % P
        current_row += 1
        if current_row == matrix.shape[0]:
            break
    return current_row


def det3(matrix):
    a, b, c = matrix
    return int(np.dot(a, np.cross(b, c))) % P


def pencil_value(matrices, direction):
    return np.einsum("i,ijk->jk", direction, matrices) % P


def verify_marks(root, count, name):
    upper3 = np.triu_indices(3)
    upper6 = np.triu_indices(6)
    trace_weights = np.where(upper6[0] == upper6[1], 1, 2)
    with np.load(root / name, allow_pickle=False) as witness:
        coefficients, directions, kernels, normals = [
            witness[key] for key in ("A", "C", "K", "OS")
        ]
    with np.load(root / f"normal{count}_deform.npz", allow_pickle=False) as tangent:
        change, dc, dk, df, f, local_matrices, tests = [
            tangent[key] for key in ("dA", "dC", "dK", "df", "f", "F", "test")
        ]

    assert np.array_equal(coefficients, coefficients.transpose(0, 2, 1))
    assert np.array_equal(change, change.transpose(0, 2, 1))
    assert len(directions) == count
    assert rank(normals) == count
    normalized = set()
    ambient_normals = []
    for i, (c, kernel) in enumerate(zip(directions, kernels)):
        pivot = int(np.flatnonzero(c)[0])
        normalized.add(tuple(c * pow(int(c[pivot]), -1, P) % P))
        assert dc[i, pivot] == 0

        value = pencil_value(coefficients, c)
        assert rank(value) == rank(kernel) == 3
        assert not np.any(value @ kernel % P)
        restriction = (kernel.T @ coefficients @ kernel) % P
        restricted = restriction[:, upper3[0], upper3[1]]
        assert rank(restricted) == 5
        assert not np.any(restricted @ f[i] % P)

        local_normal = local_matrices[i]
        weighted = local_normal[upper3] * np.where(upper3[0] == upper3[1], 1, 2)
        assert np.array_equal(weighted % P, f[i])
        normal = (kernel @ local_normal @ kernel.T)[upper6] * trace_weights % P
        ambient_normals.append(normal)
        assert np.array_equal(np.outer(c, normal).ravel() % P, normals[i])

        variation = pencil_value(change, c) + pencil_value(coefficients, dc[i])
        assert not np.any((variation @ kernel + value @ dk[i]) % P)
        derivative = (
            dk[i].T @ coefficients @ kernel
            + kernel.T @ coefficients @ dk[i]
            + kernel.T @ change @ kernel
        )
        drestricted = derivative[:, upper3[0], upper3[1]]
        assert not np.any((drestricted @ f[i] + restricted @ df[i]) % P)

        dlocal = np.zeros((3, 3), dtype=np.int64)
        dlocal[upper3] = df[i] * np.where(upper3[0] == upper3[1], 1, pow(2, -1, P))
        dlocal[(upper3[1], upper3[0])] = dlocal[upper3]
        determinant = det3(local_normal)
        slope = 0
        for column in range(3):
            replaced = local_normal.copy()
            replaced[:, column] = dlocal[:, column]
            slope += det3(replaced)
        assert np.array_equal(tests[i], [determinant, slope % P])
        assert determinant or slope % P
    assert len(normalized) == count

    with np.load(root / f"segre{count}_cert.npz", allow_pickle=False) as segre:
        rows, inverse, saved_normals = [segre[key] for key in ("rows", "inv", "W")]
    ambient_normals = np.array(ambient_normals)
    assert np.array_equal(ambient_normals, saved_normals)
    ca, cb = np.array(list(combinations(range(6), 2))).T
    wa, wb = np.array(list(combinations(range(21), 2))).T
    columns = []
    for i, j in combinations(range(count), 2):
        c_cross = directions[i, ca] * directions[j, cb] - directions[i, cb] * directions[j, ca]
        w_cross = (
            ambient_normals[i, wa] * ambient_normals[j, wb]
            - ambient_normals[i, wb] * ambient_normals[j, wa]
        )
        columns.append(np.outer(c_cross, w_cross).ravel()[rows] % P)
    verify_inverse(np.array(columns).T, inverse)
    print(f"{count} distinct marked ranks, tangents, and Segre inverse minor verified")


def verify_inverse(matrix, inverse):
    identity = np.eye(matrix.shape[0], dtype=np.int64)
    assert np.array_equal(matrix @ inverse % P, identity)
    assert np.array_equal(inverse @ matrix % P, identity)


def verify_residual(root, replay, count, even_rank, odd_rank, residual_rank):
    for parity, expected in ((0, even_rank), (1, odd_rank)):
        with np.load(replay / f"ivhs{count}_parity{parity}.npz", allow_pickle=False) as result:
            assert int(result["rank"]) == expected
            assert result["D"].shape == (count + 55, 216)
    with np.load(root / f"odd{count}_inverse_cert.npz", allow_pickle=False) as certificate:
        rows, columns, saved, inverse = [certificate[key] for key in ("rows", "cols", "M", "inv")]
    with np.load(replay / f"ivhs{count}_first_order.npz", allow_pickle=False) as result:
        minor = result["residual"][np.ix_(rows, columns)]
    assert minor.shape == (residual_rank, residual_rank)
    assert np.array_equal(minor, saved)
    verify_inverse(minor, inverse)
    print(f"{count} marks: even rank {even_rank}, odd rank {odd_rank}, residual rank {residual_rank}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="directory of regenerated IVHS arrays")
    args = parser.parse_args()
    evidence = Path(__file__).resolve().parent
    for count, name, even, odd, residual in (
        (19, "all18.npz", 1711, 1034, 11),
        (22, "dependent22_smoothable.npz", 1771, 1188, 22),
    ):
        verify_marks(evidence, count, name)
        if args.replay:
            verify_residual(evidence, args.replay, count, even, odd, residual)
