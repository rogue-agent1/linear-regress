#!/usr/bin/env python3
"""linear_regress - Linear, ridge, and polynomial regression."""
import sys, json, math

def mean(xs): return sum(xs)/len(xs)

def simple_linear(X, y):
    mx, my = mean(X), mean(y)
    num = sum((x-mx)*(yi-my) for x,yi in zip(X,y))
    den = sum((x-mx)**2 for x in X)
    b1 = num/den if den else 0; b0 = my - b1*mx
    return b0, b1

def r_squared(y, y_pred):
    my = mean(y)
    ss_res = sum((yi-yp)**2 for yi,yp in zip(y,y_pred))
    ss_tot = sum((yi-my)**2 for yi in y)
    return 1 - ss_res/ss_tot if ss_tot else 0

def multi_linear(X, y):
    n = len(X); m = len(X[0])
    Xt = [[X[i][j] for i in range(n)] for j in range(m)]
    XtX = [[sum(Xt[i][k]*X[k][j] for k in range(n)) for j in range(m)] for i in range(m)]
    Xty = [sum(Xt[i][k]*y[k] for k in range(n)) for i in range(m)]
    # Solve via Gauss elimination
    aug = [XtX[i] + [Xty[i]] for i in range(m)]
    for i in range(m):
        mx = max(range(i,m), key=lambda r: abs(aug[r][i]))
        aug[i], aug[mx] = aug[mx], aug[i]
        for j in range(i+1, m):
            f = aug[j][i]/aug[i][i] if aug[i][i] else 0
            for k in range(m+1): aug[j][k] -= f*aug[i][k]
    w = [0]*m
    for i in range(m-1, -1, -1):
        w[i] = (aug[i][m] - sum(aug[i][j]*w[j] for j in range(i+1,m))) / aug[i][i] if aug[i][i] else 0
    return w

def ridge(X, y, alpha=1.0):
    n = len(X); m = len(X[0])
    Xt = [[X[i][j] for i in range(n)] for j in range(m)]
    XtX = [[sum(Xt[i][k]*X[k][j] for k in range(n)) + (alpha if i==j else 0) for j in range(m)] for i in range(m)]
    Xty = [sum(Xt[i][k]*y[k] for k in range(n)) for i in range(m)]
    aug = [XtX[i] + [Xty[i]] for i in range(m)]
    for i in range(m):
        mx = max(range(i,m), key=lambda r: abs(aug[r][i]))
        aug[i], aug[mx] = aug[mx], aug[i]
        for j in range(i+1, m):
            f = aug[j][i]/aug[i][i] if aug[i][i] else 0
            for k in range(m+1): aug[j][k] -= f*aug[i][k]
    w = [0]*m
    for i in range(m-1, -1, -1):
        w[i] = (aug[i][m] - sum(aug[i][j]*w[j] for j in range(i+1,m))) / aug[i][i] if aug[i][i] else 0
    return w

def main():
    print("Linear regression demo\n")
    X = [1,2,3,4,5,6,7,8,9,10]
    y = [2.1,4.0,5.8,8.1,10.2,11.8,14.1,16.0,17.9,20.1]
    b0, b1 = simple_linear(X, y)
    pred = [b0+b1*x for x in X]
    r2 = r_squared(y, pred)
    print(f"Simple: y = {b0:.2f} + {b1:.2f}x, R²={r2:.4f}")
    # Multi
    X2 = [[1,x,x**2] for x in X]
    w = multi_linear(X2, y)
    pred2 = [sum(w[j]*X2[i][j] for j in range(3)) for i in range(len(X))]
    r2_2 = r_squared(y, pred2)
    print(f"Poly(2): R²={r2_2:.4f}, coeffs={[round(c,3) for c in w]}")
    # Ridge
    wr = ridge(X2, y, alpha=0.1)
    print(f"Ridge:   coeffs={[round(c,3) for c in wr]}")

if __name__ == "__main__":
    main()
