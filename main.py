import math
import random

EPS = 1e-12

def copy_matrix(A):
    return [row[:] for row in A]

def identity(n):
    I = [[0.0]*n for _ in range(n)]
    for i in range(n):
        I[i][i] = 1.0
    return I

def mat_vec_mul(A, x):
    n = len(A)
    m = len(A[0])
    res = [0.0]*n
    for i in range(n):
        s = 0.0
        for j in range(m):
            s += A[i][j]*x[j]
        res[i] = s
    return res

def mat_mul(A, B):
    n = len(A)
    k = len(A[0])
    m = len(B[0])
    res = [[0.0]*m for _ in range(n)]
    for i in range(n):
        for t in range(k):
            ait = A[i][t]
            if abs(ait) < 1e-18:
                continue
            for j in range(m):
                res[i][j] += ait * B[t][j]
    return res

def mat_add(A, B):
    n = len(A)
    m = len(A[0])
    R = [[0.0]*m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            R[i][j] = A[i][j] + B[i][j]
    return R

def mat_sub(A, B):
    n = len(A)
    m = len(A[0])
    R = [[0.0]*m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            R[i][j] = A[i][j] - B[i][j]
    return R

def transpose(A):
    n = len(A)
    m = len(A[0])
    T = [[0.0]*n for _ in range(m)]
    for i in range(n):
        for j in range(m):
            T[j][i] = A[i][j]
    return T

def norm_inf(A):
    n = len(A)
    m = len(A[0])
    best = 0.0
    for i in range(n):
        s = 0.0
        for j in range(m):
            s += abs(A[i][j])
        best = max(best, s)
    return best

def vec_norm2(x):
    return math.sqrt(sum(v*v for v in x))

def dot(a, b):
    return sum(a[i]*b[i] for i in range(len(a)))

def pretty(A, digits=6):
    for row in A:
        print([round(v, digits) for v in row])

# LU factorization 

def lu_decompose(A):
    n = len(A)
    M = copy_matrix(A)
    p = list(range(n))
    L = identity(n)
    U = [[0.0]*n for _ in range(n)]

    for k in range(n):
        pivot = k
        for r in range(k, n):
            if abs(M[r][k]) > abs(M[pivot][k]):
                pivot = r
        if abs(M[pivot][k]) < EPS:
            raise ValueError("Matrix seems singular (pivot ~ 0)")

        if pivot != k:
            M[k], M[pivot] = M[pivot], M[k]
            p[k], p[pivot] = p[pivot], p[k]
            for j in range(k):
                L[k][j], L[pivot][j] = L[pivot][j], L[k][j]

        U[k][k] = M[k][k]
        for j in range(k+1, n):
            U[k][j] = M[k][j]
        for i in range(k+1, n):
            L[i][k] = M[i][k] / U[k][k]
            for j in range(k+1, n):
                M[i][j] -= L[i][k] * U[k][j]
            M[i][k] = 0.0

    return p, L, U

def forward_sub(L, b):
    n = len(L)
    y = [0.0]*n
    for i in range(n):
        s = b[i]
        for j in range(i):
            s -= L[i][j]*y[j]
        y[i] = s
    return y

def back_sub(U, y):
    n = len(U)
    x = [0.0]*n
    for i in range(n-1, -1, -1):
        s = y[i]
        for j in range(i+1, n):
            s -= U[i][j]*x[j]
        if abs(U[i][i]) < EPS:
            raise ValueError("Matrix seems singular during back substitution.")
        x[i] = s / U[i][i]
    return x

def apply_perm(p, b):
    n = len(b)
    out = [0.0]*n
    for i in range(n):
        out[i] = b[i]
    return out

def inverse_lu(A):
    n = len(A)
    p, L, U = lu_decompose(A)
    Inv = [[0.0]*n for _ in range(n)]
    I = identity(n)
    for col in range(n):
        b = [I[i][col] for i in range(n)]
        y = forward_sub(L, b)
        x = back_sub(U, y)
        for i in range(n):
            Inv[i][col] = x[i]
    return Inv




# Iterative inverse


def norm1(A):
    n = len(A)
    m = len(A[0])
    best = 0.0
    for j in range(m):
        s = 0.0
        for i in range(n):
            s += abs(A[i][j])
        best = max(best, s)
    return best

def inverse_iterative(A, max_iter=50, tol=1e-10, verbose=True):
    n = len(A)
    AT = transpose(A)
    a1 = norm1(A)
    ainf = norm_inf(A)
    if a1 < EPS or ainf < EPS:
        raise ValueError("Bad norms, matrix might be zero/singular.")

    B = [[AT[i][j] / (a1*ainf) for j in range(n)] for i in range(n)]
    I = identity(n)

    for it in range(1, max_iter+1):
        AB = mat_mul(A, B)
        R = mat_sub(I, AB)
        err = norm_inf(R)

        if verbose:
            print(f"iter {it}: residual ||I - A*B||_inf = {err:.3e}")

        if err < tol:
            return B

        twoI_minus_AB = mat_sub([[2.0*I[i][j] for j in range(n)] for i in range(n)], AB)
        B = mat_mul(B, twoI_minus_AB)

    return B





# Power Method


def power_method(A, max_iter=200, tol=1e-10, verbose=True):
    n = len(A)
    x = [random.random() for _ in range(n)]
    nx = vec_norm2(x)
    x = [v/nx for v in x]

    lam_old = 0.0
    for it in range(1, max_iter+1):
        y = mat_vec_mul(A, x)
        ny = vec_norm2(y)
        if ny < EPS:
            raise ValueError("Power method failed: vector norm became 0.")
        x = [v/ny for v in y]
        
        Ax = mat_vec_mul(A, x)
        lam = dot(x, Ax)

        if verbose:
            print(f"iter {it}: lambda ≈ {lam:.10f}")

        if abs(lam - lam_old) < tol:
            return lam, x
        lam_old = lam

    return lam_old, x

# Jacobi eigenvalue method

def max_offdiag(A):
    n = len(A)
    p = 0
    q = 1
    best = 0.0
    for i in range(n):
        for j in range(i+1, n):
            if abs(A[i][j]) > best:
                best = abs(A[i][j])
                p, q = i, j
    return best, p, q

def jacobi_eigen(A, max_iter=200, tol=1e-10, verbose=True):
    n = len(A)
    M = copy_matrix(A)
    V = identity(n)

    for it in range(1, max_iter+1):
        off, p, q = max_offdiag(M)
        if verbose:
            print(f"iter {it}: max offdiag = {off:.3e} at ({p},{q})")
        if off < tol:
            break

        if abs(M[p][p] - M[q][q]) < EPS:
            phi = math.pi / 4
        else:
            phi = 0.5 * math.atan2(2*M[p][q], (M[q][q] - M[p][p]))

        c = math.cos(phi)
        s = math.sin(phi)

        app = M[p][p]
        aqq = M[q][q]
        apq = M[p][q]

        M[p][p] = c*c*app - 2*s*c*apq + s*s*aqq
        M[q][q] = s*s*app + 2*s*c*apq + c*c*aqq
        M[p][q] = 0.0
        M[q][p] = 0.0

        for k in range(n):
            if k != p and k != q:
                mkp = M[k][p]
                mkq = M[k][q]
                M[k][p] = c*mkp - s*mkq
                M[p][k] = M[k][p]
                M[k][q] = s*mkp + c*mkq
                M[q][k] = M[k][q]

        for k in range(n):
            vkp = V[k][p]
            vkq = V[k][q]
            V[k][p] = c*vkp - s*vkq
            V[k][q] = s*vkp + c*vkq

    eigenvalues = [M[i][i] for i in range(n)]
    return eigenvalues, V





if __name__ == "__main__":
    A = [
        [4, 1, 1],
        [1, 3, 0],
        [1, 0, 2],
    ]

    print("A =")
    pretty(A)

    print("\nLU factorization-------------------")
    Ainv_lu = inverse_lu(A)
    print("A^-1 (LU) =")
    pretty(Ainv_lu)
    print("Check A * A^-1 =")
    pretty(mat_mul(A, Ainv_lu))

    print("\nIterative method-------------------")
    Ainv_it = inverse_iterative(A, max_iter=50, tol=1e-10, verbose=True)
    print("A^-1 (Iterative) =")
    pretty(Ainv_it)
    print("Check A * A^-1 =")
    pretty(mat_mul(A, Ainv_it))

    print("\nPower Method-------------------")
    lam, v = power_method(A, max_iter=200, tol=1e-10, verbose=True)
    print(f"Dominant eigenvalue ≈ {lam:.10f}")
    print("Eigenvector ≈", [round(x, 6) for x in v])

    print("\nJacobi Method-------------------")
    evals, V = jacobi_eigen(A, max_iter=200, tol=1e-10, verbose=True)
    print("Eigenvalues ≈", [round(x, 10) for x in evals])
    print("Eigenvectors matrix V (columns are eigenvectors):")
    pretty(V)
