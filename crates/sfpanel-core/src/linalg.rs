use crate::error::SfError;

/// Contiguous row-major dense `f64` matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseMatrix {
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// Row-major entries of length `rows * cols`.
    pub data: Vec<f64>,
}

impl DenseMatrix {
    /// Creates a zero-initialized `rows x cols` matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows.saturating_mul(cols)],
        }
    }

    /// Creates an `n x n` identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.set(i, i, 1.0);
        }
        m
    }

    /// Creates a matrix from a flat row-major vector, checking exact length.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self, SfError> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(SfError::InvalidInput(format!(
                "matrix shape {rows}x{cols} does not match data length {}",
                data.len()
            )));
        }
        Ok(Self { rows, cols, data })
    }

    /// Creates a matrix from row slices, checking rectangularity and finite entries.
    pub fn from_rows(rows_slice: &[Vec<f64>]) -> Result<Self, SfError> {
        if rows_slice.is_empty() {
            return Err(SfError::InvalidInput("matrix has zero rows".to_string()));
        }
        let cols = rows_slice[0].len();
        if cols == 0 {
            return Err(SfError::InvalidInput("matrix has zero columns".to_string()));
        }
        let mut data = Vec::with_capacity(rows_slice.len().saturating_mul(cols));
        for (r, row) in rows_slice.iter().enumerate() {
            if row.len() != cols {
                return Err(SfError::InvalidInput(format!(
                    "row {r} length {} != expected {cols}",
                    row.len()
                )));
            }
            for (c, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(SfError::InvalidInput(format!(
                        "non-finite matrix entry at ({r}, {c})"
                    )));
                }
                data.push(v);
            }
        }
        Ok(Self {
            rows: rows_slice.len(),
            cols,
            data,
        })
    }

    /// Returns entry `(r, c)`.
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    /// Sets entry `(r, c)` to `val`.
    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    /// Adds `val` to entry `(r, c)`.
    #[inline]
    pub fn add_assign(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] += val;
    }

    /// Returns a slice for row `r`.
    #[inline]
    pub fn row(&self, r: usize) -> &[f64] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    /// Returns a mutable slice for row `r`.
    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f64] {
        let start = r * self.cols;
        &mut self.data[start..start + self.cols]
    }

    /// Returns the transpose `self^T`.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            let row = self.row(r);
            for (c, &val) in row.iter().enumerate() {
                out.set(c, r, val);
            }
        }
        out
    }

    /// Computes `self * rhs`.
    pub fn matmul(&self, rhs: &Self) -> Result<Self, SfError> {
        if self.cols != rhs.rows {
            return Err(SfError::InvalidInput(format!(
                "matmul dimension mismatch: {}x{} * {}x{}",
                self.rows, self.cols, rhs.rows, rhs.cols
            )));
        }
        let mut out = Self::zeros(self.rows, rhs.cols);
        for i in 0..self.rows {
            let a_row = self.row(i);
            let c_row = out.row_mut(i);
            for (k, &aik) in a_row.iter().enumerate() {
                if aik == 0.0 {
                    continue;
                }
                let b_row = rhs.row(k);
                for j in 0..rhs.cols {
                    c_row[j] += aik * b_row[j];
                }
            }
        }
        Ok(out)
    }

    /// Computes `self^T * rhs`.
    pub fn transpose_mul(&self, rhs: &Self) -> Result<Self, SfError> {
        if self.rows != rhs.rows {
            return Err(SfError::InvalidInput(format!(
                "transpose_mul dimension mismatch: ({}x{})^T * {}x{}",
                self.rows, self.cols, rhs.rows, rhs.cols
            )));
        }
        let mut out = Self::zeros(self.cols, rhs.cols);
        for k in 0..self.rows {
            let a_row = self.row(k);
            let b_row = rhs.row(k);
            for (i, &aki) in a_row.iter().enumerate() {
                if aki == 0.0 {
                    continue;
                }
                let c_row = out.row_mut(i);
                for j in 0..rhs.cols {
                    c_row[j] += aki * b_row[j];
                }
            }
        }
        Ok(out)
    }

    /// Computes `self * v`.
    pub fn matvec(&self, v: &[f64]) -> Result<Vec<f64>, SfError> {
        if self.cols != v.len() {
            return Err(SfError::InvalidInput(format!(
                "matvec dimension mismatch: {}x{} * {}",
                self.rows,
                self.cols,
                v.len()
            )));
        }
        let mut out = vec![0.0; self.rows];
        for (i, dst) in out.iter_mut().enumerate() {
            let row = self.row(i);
            let mut sum = 0.0;
            for j in 0..self.cols {
                sum += row[j] * v[j];
            }
            *dst = sum;
        }
        Ok(out)
    }

    /// Computes `self^T * v`.
    pub fn transpose_matvec(&self, v: &[f64]) -> Result<Vec<f64>, SfError> {
        if self.rows != v.len() {
            return Err(SfError::InvalidInput(format!(
                "transpose_matvec dimension mismatch: ({}x{})^T * {}",
                self.rows,
                self.cols,
                v.len()
            )));
        }
        let mut out = vec![0.0; self.cols];
        for (i, &vi) in v.iter().enumerate() {
            if vi == 0.0 {
                continue;
            }
            let row = self.row(i);
            for j in 0..self.cols {
                out[j] += row[j] * vi;
            }
        }
        Ok(out)
    }

    /// Symmetrizes `(self + self^T) / 2` in place.
    pub fn symmetrize(&mut self) -> Result<(), SfError> {
        if self.rows != self.cols {
            return Err(SfError::InvalidInput(
                "cannot symmetrize non-square matrix".to_string(),
            ));
        }
        for i in 0..self.rows {
            for j in (i + 1)..self.cols {
                let avg = 0.5 * (self.get(i, j) + self.get(j, i));
                self.set(i, j, avg);
                self.set(j, i, avg);
            }
        }
        Ok(())
    }

    /// Returns the lower-triangular Cholesky factor `L` (`A = L * L^T`).
    pub fn cholesky(&self) -> Result<Self, SfError> {
        if self.rows != self.cols {
            return Err(SfError::InvalidInput(
                "cholesky requires a square matrix".to_string(),
            ));
        }
        let n = self.rows;
        let mut l = Self::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let mut sum = 0.5 * (self.get(i, j) + self.get(j, i));
                for k in 0..j {
                    sum -= l.get(i, k) * l.get(j, k);
                }
                if i == j {
                    if !sum.is_finite() || sum <= 1e-15 {
                        return Err(SfError::SingularMatrix(format!(
                            "matrix is not positive definite at pivot {i} (value={sum})"
                        )));
                    }
                    l.set(i, j, sum.sqrt());
                } else {
                    let diag = l.get(j, j);
                    l.set(i, j, sum / diag);
                }
            }
        }
        Ok(l)
    }

    /// Cholesky with adaptive diagonal ridge fallback for safeguarded Hessian inversion.
    pub fn cholesky_with_ridge(&self, min_ridge: f64) -> Result<(Self, f64), SfError> {
        if let Ok(l) = self.cholesky() {
            return Ok((l, 0.0));
        }
        let n = self.rows;
        let scale = (0..n).map(|i| self.get(i, i).abs()).fold(1.0_f64, f64::max);
        let mut ridge = min_ridge.max(1e-12 * scale);
        for _ in 0..20 {
            let mut m = self.clone();
            for i in 0..n {
                m.add_assign(i, i, ridge);
            }
            if let Ok(l) = m.cholesky() {
                return Ok((l, ridge));
            }
            ridge *= 10.0;
        }
        Err(GlimmixFallback::err())
    }

    /// Solves `L * L^T * x = b` given lower Cholesky factor `L`.
    pub fn chol_solve_vec(l: &Self, b: &[f64]) -> Result<Vec<f64>, SfError> {
        let n = l.rows;
        if n != l.cols || n != b.len() {
            return Err(SfError::InvalidInput(
                "chol_solve_vec dimension mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut sum = b[i];
            let row = l.row(i);
            for k in 0..i {
                sum -= row[k] * y[k];
            }
            y[i] = sum / row[i];
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for (k, &xk) in x.iter().enumerate().skip(i + 1) {
                sum -= l.get(k, i) * xk;
            }
            x[i] = sum / l.get(i, i);
        }
        Ok(x)
    }

    /// Solves `L * L^T * X = B` given lower Cholesky factor `L`.
    pub fn chol_solve_mat(l: &Self, b: &Self) -> Result<Self, SfError> {
        let n = l.rows;
        if n != l.cols || n != b.rows {
            return Err(SfError::InvalidInput(
                "chol_solve_mat dimension mismatch".to_string(),
            ));
        }
        let m = b.cols;
        let mut y = Self::zeros(n, m);
        for i in 0..n {
            let l_row = l.row(i);
            let lii = l_row[i];
            for c in 0..m {
                let mut sum = b.get(i, c);
                for (k, &lk) in l_row.iter().enumerate().take(i) {
                    sum -= lk * y.get(k, c);
                }
                y.set(i, c, sum / lii);
            }
        }
        let mut x = Self::zeros(n, m);
        for i in (0..n).rev() {
            let lii = l.get(i, i);
            for c in 0..m {
                let mut sum = y.get(i, c);
                for k in (i + 1)..n {
                    sum -= l.get(k, i) * x.get(k, c);
                }
                x.set(i, c, sum / lii);
            }
        }
        Ok(x)
    }

    /// Computes `A^-1` for a symmetric positive definite matrix `A`.
    pub fn spd_inv(&self) -> Result<Self, SfError> {
        let l = self.cholesky()?;
        let eye = Self::identity(l.rows);
        Self::chol_solve_mat(&l, &eye)
    }

    /// Solves a general square linear system `A * x = b` via Gaussian elimination with partial pivoting.
    pub fn lu_solve_vec(&self, b: &[f64]) -> Result<Vec<f64>, SfError> {
        if self.rows != self.cols || self.rows != b.len() {
            return Err(SfError::InvalidInput(
                "lu_solve_vec dimension mismatch".to_string(),
            ));
        }
        let n = self.rows;
        let mut a = self.clone();
        let mut rhs = b.to_vec();
        for k in 0..n {
            let mut piv_row = k;
            let mut piv_val = a.get(k, k).abs();
            for i in (k + 1)..n {
                let v = a.get(i, k).abs();
                if v > piv_val {
                    piv_val = v;
                    piv_row = i;
                }
            }
            if !piv_val.is_finite() || piv_val <= 1e-14 {
                return Err(SfError::SingularMatrix(format!("zero pivot at column {k}")));
            }
            if piv_row != k {
                for j in k..n {
                    let tmp = a.get(k, j);
                    a.set(k, j, a.get(piv_row, j));
                    a.set(piv_row, j, tmp);
                }
                rhs.swap(k, piv_row);
            }
            let akk = a.get(k, k);
            for i in (k + 1)..n {
                let factor = a.get(i, k) / akk;
                if factor == 0.0 {
                    continue;
                }
                a.set(i, k, 0.0);
                for j in (k + 1)..n {
                    let v = a.get(i, j) - factor * a.get(k, j);
                    a.set(i, j, v);
                }
                rhs[i] -= factor * rhs[k];
            }
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = rhs[i];
            for (j, &xj) in x.iter().enumerate().skip(i + 1) {
                sum -= a.get(i, j) * xj;
            }
            x[i] = sum / a.get(i, i);
        }
        Ok(x)
    }

    /// Computes eigenvalues (descending) and orthonormal eigenvectors of a symmetric matrix via Jacobi rotations.
    pub fn sym_eigen(&self) -> Result<(Vec<f64>, Self), SfError> {
        if self.rows != self.cols {
            return Err(SfError::InvalidInput(
                "sym_eigen requires a square matrix".to_string(),
            ));
        }
        let n = self.rows;
        if n == 0 {
            return Ok((Vec::new(), Self::zeros(0, 0)));
        }
        let mut a = self.clone();
        a.symmetrize()?;
        let mut v = Self::identity(n);
        for _sweep in 0..80 {
            let mut max_off = 0.0;
            for p in 0..n {
                for q in (p + 1)..n {
                    let apq = a.get(p, q);
                    let val = apq.abs();
                    if val > max_off {
                        max_off = val;
                    }
                    if val <= 1e-14 {
                        continue;
                    }
                    let app = a.get(p, p);
                    let aqq = a.get(q, q);
                    let tau = (aqq - app) / (2.0 * apq);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;

                    a.set(p, p, app - t * apq);
                    a.set(q, q, aqq + t * apq);
                    a.set(p, q, 0.0);
                    a.set(q, p, 0.0);
                    for r in 0..n {
                        if r != p && r != q {
                            let arp = a.get(r, p);
                            let arq = a.get(r, q);
                            a.set(r, p, c * arp - s * arq);
                            a.set(p, r, a.get(r, p));
                            a.set(r, q, s * arp + c * arq);
                            a.set(q, r, a.get(r, q));
                        }
                        let vrp = v.get(r, p);
                        let vrq = v.get(r, q);
                        v.set(r, p, c * vrp - s * vrq);
                        v.set(r, q, s * vrp + c * vrq);
                    }
                }
            }
            if max_off <= 1e-14 {
                break;
            }
        }
        let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (a.get(i, i), i)).collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut evals = Vec::with_capacity(n);
        let mut evecs = Self::zeros(n, n);
        for (new_c, &(val, old_c)) in pairs.iter().enumerate() {
            evals.push(val);
            for r in 0..n {
                evecs.set(r, new_c, v.get(r, old_c));
            }
        }
        Ok((evals, evecs))
    }

    /// Computes a symmetric matrix inverse, clamping tiny/negative eigenvalues if needed for indefinite Hessians.
    pub fn robust_spd_inv(&self) -> Result<(Self, bool), SfError> {
        if let Ok(inv) = self.spd_inv() {
            return Ok((inv, false));
        }
        let (evals, evecs) = self.sym_eigen()?;
        let n = self.rows;
        let max_ev = evals.iter().copied().fold(0.0_f64, f64::max).max(1.0);
        let floor = 1e-8 * max_ev;
        let mut inv = Self::zeros(n, n);
        for (k, &ev_raw) in evals.iter().enumerate() {
            let ev = ev_raw.max(floor);
            let w = 1.0 / ev;
            for i in 0..n {
                let vi = evecs.get(i, k);
                for j in i..n {
                    let add = w * vi * evecs.get(j, k);
                    inv.add_assign(i, j, add);
                    if i != j {
                        inv.add_assign(j, i, add);
                    }
                }
            }
        }
        Ok((inv, true))
    }
}

struct GlimmixFallback;
impl GlimmixFallback {
    fn err() -> SfError {
        SfError::SingularMatrix("failed to obtain positive definite matrix with ridge".to_string())
    }
}

/// Result of an Ordinary Least Squares fit `y = X * beta + e`.
#[derive(Debug, Clone, PartialEq)]
pub struct OlsFit {
    /// Coefficient estimates `beta`.
    pub beta: Vec<f64>,
    /// OLS standard errors.
    pub se: Vec<f64>,
    /// Residual vector `y - X * beta`.
    pub residuals: Vec<f64>,
    /// Residual sum of squares.
    pub rss: f64,
    /// Unbiased variance estimate `rss / (n - k)`.
    pub sigma2: f64,
    /// Gaussian OLS log-likelihood at MLE `sigma2_mle = rss / n`.
    pub log_lik: f64,
    /// OLS covariance matrix `sigma2 * (X^T X)^-1` (useful as inverse-Hessian preconditioner).
    pub vcov: DenseMatrix,
}

/// Fits Ordinary Least Squares via QR / normal equations with Cholesky fallback.
pub fn ols_fit(x: &DenseMatrix, y: &[f64]) -> Result<OlsFit, SfError> {
    if x.rows != y.len() {
        return Err(SfError::InvalidInput(format!(
            "X rows ({}) != y length ({})",
            x.rows,
            y.len()
        )));
    }
    if x.rows <= x.cols {
        return Err(SfError::InvalidInput(format!(
            "insufficient observations ({}) for {} covariates",
            x.rows, x.cols
        )));
    }
    let n = x.rows;
    let k = x.cols;

    // Solve via Householder QR for numerical stability
    let mut r_mat = x.clone();
    let mut qty = y.to_vec();
    for col in 0..k {
        let mut norm_sq = 0.0;
        for row in col..n {
            let v = r_mat.get(row, col);
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if !norm.is_finite() || norm <= 1e-13 {
            return Err(SfError::SingularMatrix(format!(
                "collinear design matrix column {col}"
            )));
        }
        let x0 = r_mat.get(col, col);
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        let mut v_norm_sq = v0 * v0;
        for row in (col + 1)..n {
            let v = r_mat.get(row, col);
            v_norm_sq += v * v;
        }
        if v_norm_sq <= 1e-30 {
            continue;
        }
        let inv_v = 2.0 / v_norm_sq;
        // Apply reflector to remaining columns (col + 1)..k FIRST, keeping v = [v0, r_mat[(col+1)..n, col]] intact
        for c in (col + 1)..k {
            let mut dot = v0 * r_mat.get(col, c);
            for row in (col + 1)..n {
                dot += r_mat.get(row, col) * r_mat.get(row, c);
            }
            let scale = inv_v * dot;
            r_mat.set(col, c, r_mat.get(col, c) - scale * v0);
            for row in (col + 1)..n {
                let upd = r_mat.get(row, c) - scale * r_mat.get(row, col);
                r_mat.set(row, c, upd);
            }
        }
        // Apply reflector to qty
        let mut dot_y = v0 * qty[col];
        for (row, &qv) in qty.iter().enumerate().take(n).skip(col + 1) {
            dot_y += r_mat.get(row, col) * qv;
        }
        let scale_y = inv_v * dot_y;
        qty[col] -= scale_y * v0;
        for (row, qv) in qty.iter_mut().enumerate().take(n).skip(col + 1) {
            *qv -= scale_y * r_mat.get(row, col);
        }
        // Finally update column `col` of R
        r_mat.set(col, col, alpha);
        for row in (col + 1)..n {
            r_mat.set(row, col, 0.0);
        }
    }

    // Back-substitution on upper triangular R[0..k, 0..k]
    let mut beta = vec![0.0; k];
    for i in (0..k).rev() {
        let diag = r_mat.get(i, i);
        if !diag.is_finite() || diag.abs() <= 1e-12 {
            return Err(SfError::SingularMatrix(format!(
                "rank-deficient design matrix at column {i}"
            )));
        }
        let mut sum = qty[i];
        for (j, &bj) in beta.iter().enumerate().skip(i + 1) {
            sum -= r_mat.get(i, j) * bj;
        }
        beta[i] = sum / diag;
    }

    let fitted = x.matvec(&beta)?;
    let mut residuals = Vec::with_capacity(n);
    let mut rss = 0.0;
    for i in 0..n {
        let r = y[i] - fitted[i];
        residuals.push(r);
        rss += r * r;
    }
    let sigma2 = (rss / (n - k) as f64).max(1e-16);
    let sigma2_mle = (rss / n as f64).max(1e-16);
    let log_lik = -0.5 * (n as f64) * ((2.0 * std::f64::consts::PI * sigma2_mle).ln() + 1.0);

    // (X^T X)^-1 via R^-1 (R^-1)^T
    let mut r_inv = DenseMatrix::zeros(k, k);
    for col in 0..k {
        for i in (0..=col).rev() {
            let mut sum = if i == col { 1.0 } else { 0.0 };
            for j in (i + 1)..=col {
                sum -= r_mat.get(i, j) * r_inv.get(j, col);
            }
            r_inv.set(i, col, sum / r_mat.get(i, i));
        }
    }
    let mut se = vec![0.0; k];
    let mut vcov = DenseMatrix::zeros(k, k);
    for (i, sei) in se.iter_mut().enumerate().take(k) {
        for j in i..k {
            let mut sum = 0.0;
            for c in j..k {
                sum += r_inv.get(i, c) * r_inv.get(j, c);
            }
            let cov_ij = sigma2 * sum;
            vcov.set(i, j, cov_ij);
            vcov.set(j, i, cov_ij);
        }
        *sei = vcov.get(i, i).max(0.0).sqrt();
    }

    Ok(OlsFit {
        beta,
        se,
        residuals,
        rss,
        sigma2,
        log_lik,
        vcov,
    })
}

/// Fits multi-response OLS `Y = Z * Pi + E` where `Y` is `n x m` and `Z` is `n x q`.
/// Returns `(Pi [q x m], Residuals [n x m])`.
pub fn multi_ols_fit(
    z: &DenseMatrix,
    y: &DenseMatrix,
) -> Result<(DenseMatrix, DenseMatrix), SfError> {
    if z.rows != y.rows {
        return Err(SfError::InvalidInput(format!(
            "Z rows ({}) != Y rows ({})",
            z.rows, y.rows
        )));
    }
    if z.rows <= z.cols {
        return Err(SfError::InvalidInput(format!(
            "insufficient observations ({}) for {} instruments",
            z.rows, z.cols
        )));
    }
    let n = z.rows;
    let _q = z.cols;
    let m = y.cols;
    let ztz = z.transpose_mul(z)?;
    let chol = ztz.cholesky()?;
    let zty = z.transpose_mul(y)?;
    let pi = DenseMatrix::chol_solve_mat(&chol, &zty)?;
    let pred = z.matmul(&pi)?;
    let mut resid = DenseMatrix::zeros(n, m);
    for i in 0..n * m {
        resid.data[i] = y.data[i] - pred.data[i];
    }
    Ok((pi, resid))
}

/// Column-pivoted Householder QR rank detection for a design matrix `X` (`n x k`).
/// Returns `(reduced_matrix, kept_col_indices, dropped_col_indices)` preserving original order
/// of linearly independent columns while dropping exact or near-collinear columns.
pub fn pivoted_qr_reduce(
    x: &DenseMatrix,
    rel_tol: f64,
) -> Result<(DenseMatrix, Vec<usize>, Vec<usize>), SfError> {
    let n = x.rows;
    let k = x.cols;
    if n == 0 || k == 0 {
        return Err(SfError::InvalidInput(
            "pivoted_qr_reduce requires non-empty matrix".to_string(),
        ));
    }
    let mut a = x.clone();
    let mut perm: Vec<usize> = (0..k).collect();
    let mut col_norms_sq = vec![0.0; k];
    for (c, norm_slot) in col_norms_sq.iter_mut().enumerate().take(k) {
        let mut s = 0.0;
        for r in 0..n {
            let v = a.get(r, c);
            s += v * v;
        }
        *norm_slot = s;
    }

    let max_steps = n.min(k);
    let mut r_diag = vec![0.0; max_steps];
    for step in 0..max_steps {
        // Choose pivot column with largest remaining norm squared
        let mut piv = step;
        let mut best_norm = col_norms_sq[step];
        for (c, &cn) in col_norms_sq.iter().enumerate().take(k).skip(step + 1) {
            if cn > best_norm {
                best_norm = cn;
                piv = c;
            }
        }
        if piv != step {
            perm.swap(step, piv);
            col_norms_sq.swap(step, piv);
            for r in 0..n {
                let tmp = a.get(r, step);
                a.set(r, step, a.get(r, piv));
                a.set(r, piv, tmp);
            }
        }

        let mut norm_sq = 0.0;
        for r in step..n {
            let v = a.get(r, step);
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        r_diag[step] = norm;
        if !norm.is_finite() || norm <= 1e-15 {
            break;
        }

        let x0 = a.get(step, step);
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        let mut v_norm_sq = v0 * v0;
        for r in (step + 1)..n {
            let v = a.get(r, step);
            v_norm_sq += v * v;
        }
        if v_norm_sq <= 1e-30 {
            a.set(step, step, alpha);
            for r in (step + 1)..n {
                a.set(r, step, 0.0);
            }
            continue;
        }
        let inv_v = 2.0 / v_norm_sq;
        for (c, norm_slot) in col_norms_sq.iter_mut().enumerate().take(k).skip(step + 1) {
            let mut dot = v0 * a.get(step, c);
            for r in (step + 1)..n {
                dot += a.get(r, step) * a.get(r, c);
            }
            let scale = inv_v * dot;
            a.set(step, c, a.get(step, c) - scale * v0);
            for r in (step + 1)..n {
                let upd = a.get(r, c) - scale * a.get(r, step);
                a.set(r, c, upd);
            }
            // Recompute trailing column norm squared accurately to avoid cancellation
            let mut ns = 0.0;
            for r in (step + 1)..n {
                let v = a.get(r, c);
                ns += v * v;
            }
            *norm_slot = ns;
        }
        a.set(step, step, alpha);
        for r in (step + 1)..n {
            a.set(r, step, 0.0);
        }
    }

    let r0 = r_diag.first().copied().unwrap_or(0.0);
    let thresh = (rel_tol.max(1e-12) * r0 * (n.max(k) as f64).sqrt()).max(1e-12);
    let mut rank = 0usize;
    for &d_val in &r_diag {
        if d_val > thresh {
            rank += 1;
        } else {
            break;
        }
    }
    if rank == 0 {
        return Err(SfError::SingularMatrix(
            "design matrix has numerical rank zero".to_string(),
        ));
    }

    let mut kept: Vec<usize> = perm[..rank].to_vec();
    kept.sort_unstable();
    let mut dropped: Vec<usize> = perm[rank..].to_vec();
    dropped.sort_unstable();

    if dropped.is_empty() {
        return Ok((x.clone(), kept, dropped));
    }
    let mut reduced = DenseMatrix::zeros(n, kept.len());
    for (new_c, &old_c) in kept.iter().enumerate() {
        for r in 0..n {
            reduced.set(r, new_c, x.get(r, old_c));
        }
    }
    Ok((reduced, kept, dropped))
}

/// Computes the symmetric sandwich matrix `bread * meat * bread^T` for Huber-White / CRV1 VCE.
pub fn sandwich_vcov(bread: &DenseMatrix, meat: &DenseMatrix) -> Result<DenseMatrix, SfError> {
    let bm = bread.matmul(meat)?;
    let mut v = bm.matmul(&bread.transpose())?;
    v.symmetrize()?;
    Ok(v)
}

/// Computes Wald chi-squared test `H0: beta_sub = 0` for non-intercept frontier slopes.
/// Returns `(wald_chi2, df)`.
pub fn wald_joint_slopes(
    x: &DenseMatrix,
    beta: &[f64],
    vcov: &DenseMatrix,
) -> Result<(f64, usize), SfError> {
    let k = beta.len();
    let mut slope_idx = Vec::with_capacity(k);
    for c in 0..k {
        let first = x.get(0, c);
        let is_const = (1..x.rows).all(|r| (x.get(r, c) - first).abs() < 1e-12);
        if !is_const {
            slope_idx.push(c);
        }
    }
    let df = slope_idx.len();
    if df == 0 {
        return Ok((0.0, 0));
    }
    let mut b_sub = Vec::with_capacity(df);
    let mut v_sub = DenseMatrix::zeros(df, df);
    for (r, &ir) in slope_idx.iter().enumerate() {
        b_sub.push(beta[ir]);
        for (c, &ic) in slope_idx.iter().enumerate() {
            v_sub.set(r, c, vcov.get(ir, ic));
        }
    }
    let (v_inv, _) = v_sub.robust_spd_inv()?;
    let tmp = v_inv.matvec(&b_sub)?;
    let stat = b_sub
        .iter()
        .zip(tmp.iter())
        .map(|(a, b)| a * b)
        .sum::<f64>()
        .max(0.0);
    Ok((stat, df))
}
