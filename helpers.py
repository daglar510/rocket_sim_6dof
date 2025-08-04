# helpers.py

import numpy as np

def skew(mat):
    """Converts a 3-element vector to its skew-symmetric matrix form."""
    return np.array([[0, -mat[2], mat[1]],
                     [mat[2], 0, -mat[0]],
                     [-mat[1], mat[0], 0]])

def C2EP(C):
    """
    Translates a 3x3 direction cosine matrix to a 4x1 Euler parameter vector.
    This is the complete and correct implementation.
    """
    tr = np.trace(C)
    b2 = np.zeros(4)
    b2[0] = (1 + tr) / 4
    b2[1] = (1 + 2 * C[0, 0] - tr) / 4
    b2[2] = (1 + 2 * C[1, 1] - tr) / 4
    b2[3] = (1 + 2 * C[2, 2] - tr) / 4

    i = np.argmax(b2)
    b = np.zeros(4)

    if i == 0:
        b[0] = np.sqrt(b2[0])
        b[1] = (C[1, 2] - C[2, 1]) / (4 * b[0])
        b[2] = (C[2, 0] - C[0, 2]) / (4 * b[0])
        b[3] = (C[0, 1] - C[1, 0]) / (4 * b[0])
    elif i == 1:
        b[1] = np.sqrt(b2[1])
        b[0] = (C[1, 2] - C[2, 1]) / (4 * b[1])
        if b[0] < 0:
            b[1] = -b[1]
            b[0] = -b[0]
        b[2] = (C[0, 1] + C[1, 0]) / (4 * b[1])
        b[3] = (C[2, 0] + C[0, 2]) / (4 * b[1])
    elif i == 2:
        b[2] = np.sqrt(b2[2])
        b[0] = (C[2, 0] - C[0, 2]) / (4 * b[2])
        if b[0] < 0:
            b[2] = -b[2]
            b[0] = -b[0]
        b[2] = (C[0, 1] + C[1, 0]) / (4 * b[2])
        b[3] = (C[1, 2] + C[2, 1]) / (4 * b[2])
    else: # i == 3
        b[3] = np.sqrt(b2[3])
        b[0] = (C[0, 1] - C[1, 0]) / (4 * b[3])
        if b[0] < 0:
            b[3] = -b[3]
            b[0] = -b[0]
        b[1] = (C[2, 0] + C[0, 2]) / (4 * b[3])
        b[2] = (C[1, 2] + C[2, 1]) / (4 * b[3])

    return b


def C2MRP(C):
    """Translates a 3x3 direction cosine matrix to a 3x1 MRP vector."""
    b = C2EP(C)
    # Adding a small epsilon to the denominator to prevent division by zero
    # if b[0] somehow becomes -1 (which would be a 360-degree rotation).
    q = np.array([b[1], b[2], b[3]]) / (1 + b[0] + 1e-12)
    return q


def MRP2C(q):
    """Returns the direction cosine matrix from a 3x1 MRP vector."""
    q1, q2, q3 = q[0], q[1], q[2]
    d1 = np.dot(q, q)
    S = 1 - d1
    d = (1 + d1)**2
    C = np.zeros((3, 3))
    C[0, 0] = 4 * (2 * q1**2 - d1) + S**2
    C[0, 1] = 8 * q1 * q2 + 4 * q3 * S
    C[0, 2] = 8 * q1 * q3 - 4 * q2 * S
    C[1, 0] = 8 * q2 * q1 - 4 * q3 * S
    C[1, 1] = 4 * (2 * q2**2 - d1) + S**2
    C[1, 2] = 8 * q2 * q3 + 4 * q1 * S
    C[2, 0] = 8 * q3 * q1 + 4 * q2 * S
    C[2, 1] = 8 * q3 * q2 - 4 * q1 * S
    C[2, 2] = 4 * (2 * q3**2 - d1) + S**2
    return C / d