import numpy as np

# Direct methods

def cramer_method(A, b):
    det_A = np.linalg.det(A)
    if np.isclose(det_A, 0):
        return "No unique solution (Determinant is zero)"
    
    n = len(b)
    x = np.zeros(n)
    for i in range(n):
        A_temp = A.copy().astype(float)
        A_temp[:, i] = b
        x[i] = np.linalg.det(A_temp) / det_A
    return x

def gaussian_elimination(A, b):
    n = len(b)
    # Augment matrix A with vector b
    Ab = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])
    
    # Forward Elimination
    for i in range(n):
        # Partial Pivoting to avoid division by zero
        max_row = np.argmax(np.abs(Ab[i:n, i])) + i
        Ab[[i, max_row]] = Ab[[max_row, i]]
        
        for k in range(i + 1, n):
            factor = Ab[k, i] / Ab[i, i]
            Ab[k, i:] -= factor * Ab[i, i:]
            
    # Back Substitution
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (Ab[i, n] - np.dot(Ab[i, i+1:n], x[i+1:n])) / Ab[i, i]
    return x

def gauss_jordan(A, b):
    n = len(b)
    Ab = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])
    
    for i in range(n):
        # Normalize pivot row
        Ab[i] = Ab[i] / Ab[i, i]
        for j in range(n):
            if i != j:
                Ab[j] -= Ab[j, i] * Ab[i]
    return Ab[:, -1]

# Iterative methods

def jacobi_iteration(A, b, x0, tol=1e-10, max_iter=100):
    D = np.diag(np.diag(A))
    LU = A - D
    x = x0.copy().astype(float)
    
    for _ in range(max_iter):
        # Formula: x_new = D^-1 * (b - (L+U)x)
        x_new = (b - np.dot(LU, x)) / np.diag(A)
        if np.linalg.norm(x_new - x, ord=np.inf) < tol:
            return x_new
        x = x_new
    return x

def gauss_seidel(A, b, x0, tol=1e-10, max_iter=100):
    n = len(b)
    x = x0.copy().astype(float)
    
    for _ in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            # Use updated values of x as soon as they are available
            sum_j = np.dot(A[i, :i], x[:i]) + np.dot(A[i, i+1:], x_old[i+1:])
            x[i] = (b[i] - sum_j) / A[i, i]
            
        if np.linalg.norm(x - x_old, ord=np.inf) < tol:
            return x
    return x

def relaxation_method(A, b, x0, omega=1.2, tol=1e-10, max_iter=100):
    n = len(b)
    x = x0.copy().astype(float)
    
    for _ in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            sum_j = np.dot(A[i, :i], x[:i]) + np.dot(A[i, i+1:], x_old[i+1:])
            x_new = (b[i] - sum_j) / A[i, i]
            # Relaxation formula
            x[i] = (1 - omega) * x_old[i] + omega * x_new
            
        if np.linalg.norm(x - x_old, ord=np.inf) < tol:
            return x
    return x

# --- MAIN EXECUTION ---

if __name__ == "__main__":
    # Example System: 
    # 4x +  y +  z = 6
    # 2x + 5y + 2z = 9
    #  x + 2y + 4z = 7
    
    A_mat = np.array([[4, 1, 1], 
                      [2, 5, 2], 
                      [1, 2, 4]])
    b_vec = np.array([6, 9, 7])
    guess = np.zeros(len(b_vec))

    print("Direct methods:")
    print(f"Cramer's:      {cramer_method(A_mat, b_vec)}")
    print(f"Gaussian:      {gaussian_elimination(A_mat, b_vec)}")
    print(f"Gauss-Jordan:  {gauss_jordan(A_mat, b_vec)}")
    
    print("\nIterative methods:")
    print(f"Jacobi:        {jacobi_iteration(A_mat, b_vec, guess)}")
    print(f"Gauss-Seidel:  {gauss_seidel(A_mat, b_vec, guess)}")
    print(f"Relaxation:    {relaxation_method(A_mat, b_vec, guess, omega=1.1)}")