//! RFC-4180-aware CSV ingestion with missing-value handling, string-ID encoding,
//! and optional log transforms for real empirical datasets.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::error::SfError;
use crate::linalg::DenseMatrix;

/// Policy when encountering missing or non-finite values in selected CSV columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CsvMissingPolicy {
    /// Reject any missing, blank, `NA`, `NaN`, or non-finite entry with `SfError::ParseError`.
    Error,
    /// Perform listwise deletion across active columns, recording how many rows were dropped.
    DropRow,
}

/// Raw parsed CSV table preserving string fields so non-numeric identifier/label columns
/// (such as hospital names or state codes) do not block numeric column extraction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvTable {
    /// Header column names in order.
    pub headers: Vec<String>,
    /// Row-major string cells (`n_rows` vectors each of length `headers.len()`).
    pub rows: Vec<Vec<String>>,
}

/// Result of extracting selected numeric columns with listwise missing-value handling.
#[derive(Debug, Clone, PartialEq)]
pub struct CsvExtraction {
    /// Extracted columns in requested order (each of length `n_kept`).
    pub columns: Vec<Vec<f64>>,
    /// Original 0-based data row indices kept after listwise deletion.
    pub kept_rows: Vec<usize>,
    /// Number of rows dropped due to missing/non-finite entries (or non-positive values under log).
    pub n_dropped_missing: usize,
}

fn parse_csv_line(line: &str) -> Result<Vec<String>, SfError> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else {
            match ch {
                '"' if cur.trim().is_empty() => {
                    cur.clear();
                    in_quotes = true;
                }
                ',' => {
                    fields.push(cur.trim().to_string());
                    cur.clear();
                }
                '\r' => {}
                _ => cur.push(ch),
            }
        }
    }
    if in_quotes {
        return Err(SfError::ParseError(
            "unterminated quoted field in CSV row".to_string(),
        ));
    }
    fields.push(cur.trim().to_string());
    Ok(fields)
}

fn is_missing_token(raw: &str) -> bool {
    let s = raw.trim();
    s.is_empty()
        || s.eq_ignore_ascii_case("na")
        || s.eq_ignore_ascii_case("n/a")
        || s.eq_ignore_ascii_case("nan")
        || s.eq_ignore_ascii_case("null")
        || s.eq_ignore_ascii_case("none")
        || s == "."
}

impl CsvTable {
    /// Parses CSV content from an in-memory string.
    pub fn parse_str(content: &str) -> Result<Self, SfError> {
        let mut lines = content.lines().filter(|l| !l.trim().is_empty()).enumerate();
        let (_, header_line) = lines
            .next()
            .ok_or_else(|| SfError::ParseError("CSV file is empty".to_string()))?;
        let cleaned_header = header_line.strip_prefix('\u{feff}').unwrap_or(header_line);
        let headers = parse_csv_line(cleaned_header)?;
        if headers.is_empty() {
            return Err(SfError::ParseError("CSV has no columns".to_string()));
        }
        let ncols = headers.len();
        let mut rows = Vec::new();
        for (line_idx, line) in lines {
            let fields = parse_csv_line(line)?;
            if fields.len() != ncols {
                return Err(SfError::ParseError(format!(
                    "CSV row {} has {} fields, expected {ncols}",
                    line_idx + 1,
                    fields.len()
                )));
            }
            rows.push(fields);
        }
        Ok(Self { headers, rows })
    }

    /// Reads and parses a CSV file from disk.
    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Self, SfError> {
        let p = path.as_ref();
        let content = fs::read_to_string(p).map_err(|e| {
            SfError::ParseError(format!("failed to read CSV '{}': {e}", p.display()))
        })?;
        Self::parse_str(&content)
    }

    /// Returns the number of data rows.
    pub fn n_rows(&self) -> usize {
        self.rows.len()
    }

    /// Finds the 0-based index of a column by exact name (falling back to case-insensitive match).
    pub fn col_index(&self, name: &str) -> Result<usize, SfError> {
        if let Some(idx) = self.headers.iter().position(|h| h == name) {
            return Ok(idx);
        }
        if let Some(idx) = self
            .headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case(name))
        {
            return Ok(idx);
        }
        Err(SfError::InvalidInput(format!(
            "column '{name}' not found in CSV"
        )))
    }

    /// Extracts numeric columns with optional per-column `ln(...)` transformation and missing-value policy.
    /// A column spec may be `"col"` or `"ln(col)"` (or `"log(col)"`).
    pub fn extract_numeric(
        &self,
        col_specs: &[String],
        policy: CsvMissingPolicy,
    ) -> Result<CsvExtraction, SfError> {
        let mut parsed_specs: Vec<(usize, bool, String)> = Vec::with_capacity(col_specs.len());
        for raw in col_specs {
            let trimmed = raw.trim();
            let (col_name, take_log) = if let Some(inner) = trimmed
                .strip_prefix("ln(")
                .and_then(|s| s.strip_suffix(')'))
            {
                (inner.trim(), true)
            } else if let Some(inner) = trimmed
                .strip_prefix("log(")
                .and_then(|s| s.strip_suffix(')'))
            {
                (inner.trim(), true)
            } else {
                (trimmed, false)
            };
            let idx = self.col_index(col_name)?;
            parsed_specs.push((idx, take_log, trimmed.to_string()));
        }

        let mut columns: Vec<Vec<f64>> = vec![Vec::with_capacity(self.rows.len()); col_specs.len()];
        let mut kept_rows = Vec::with_capacity(self.rows.len());
        let mut n_dropped_missing = 0usize;
        let mut row_vals = vec![0.0; col_specs.len()];

        for (r_idx, row) in self.rows.iter().enumerate() {
            let mut row_ok = true;
            for (c_out, &(c_in, take_log, ref label)) in parsed_specs.iter().enumerate() {
                let cell = row[c_in].as_str();
                if is_missing_token(cell) {
                    match policy {
                        CsvMissingPolicy::DropRow => {
                            row_ok = false;
                            break;
                        }
                        CsvMissingPolicy::Error => {
                            return Err(SfError::ParseError(format!(
                                "CSV row {} col '{label}' has missing value '{cell}'",
                                r_idx + 2
                            )));
                        }
                    }
                }
                let parsed = cell.parse::<f64>();
                let val = match parsed {
                    Ok(v) if v.is_finite() => {
                        if take_log {
                            if v > 0.0 {
                                v.ln()
                            } else if policy == CsvMissingPolicy::DropRow {
                                row_ok = false;
                                break;
                            } else {
                                return Err(SfError::ParseError(format!(
                                    "CSV row {} col '{label}' non-positive value '{cell}' for log",
                                    r_idx + 2
                                )));
                            }
                        } else {
                            v
                        }
                    }
                    _ => match policy {
                        CsvMissingPolicy::DropRow => {
                            row_ok = false;
                            break;
                        }
                        CsvMissingPolicy::Error => {
                            return Err(SfError::ParseError(format!(
                                "CSV row {} col '{label}' invalid float '{cell}'",
                                r_idx + 2
                            )));
                        }
                    },
                };
                row_vals[c_out] = val;
            }
            if row_ok {
                for (c_out, &v) in row_vals.iter().enumerate() {
                    columns[c_out].push(v);
                }
                kept_rows.push(r_idx);
            } else {
                n_dropped_missing += 1;
            }
        }

        Ok(CsvExtraction {
            columns,
            kept_rows,
            n_dropped_missing,
        })
    }

    /// Extracts an integer identifier vector (e.g. panel ID or cluster ID) for a given subset of rows.
    /// Non-negative integer values are preserved directly; arbitrary non-numeric string IDs
    /// (e.g. two-letter state abbreviations) are deterministically mapped to `0..G-1`.
    /// Negative or fractional numeric strings (e.g. `"-1"`, `"1.5"`, `"NaN"`) are rejected.
    pub fn extract_ids(
        &self,
        col_name: &str,
        row_indices: &[usize],
    ) -> Result<Vec<usize>, SfError> {
        let c_in = self.col_index(col_name)?;
        let mut all_numeric = true;
        for &r in row_indices {
            let cell = self.rows[r][c_in].trim();
            if is_missing_token(cell) {
                return Err(SfError::InvalidInput(format!(
                    "missing identifier in column '{col_name}' at row {}",
                    r + 2
                )));
            }
            if cell.parse::<f64>().is_err() {
                all_numeric = false;
                break;
            }
        }

        let mut ids = Vec::with_capacity(row_indices.len());
        if all_numeric {
            for &r in row_indices {
                let cell = self.rows[r][c_in].trim();
                let v = cell.parse::<f64>().map_err(|_| {
                    SfError::InvalidInput(format!("invalid numeric id '{cell}' at row {}", r + 2))
                })?;
                if !v.is_finite() || v < 0.0 || (v - v.round()).abs() > 1e-9 {
                    return Err(SfError::InvalidInput(format!(
                        "invalid panel/cluster id '{cell}' at row {}; expected non-negative integer",
                        r + 2
                    )));
                }
                ids.push(v.round() as usize);
            }
        } else {
            let mut mapping: BTreeMap<String, usize> = BTreeMap::new();
            for &r in row_indices {
                let cell = self.rows[r][c_in].trim();
                if is_missing_token(cell) {
                    return Err(SfError::InvalidInput(format!(
                        "missing string identifier in column '{col_name}' at row {}",
                        r + 2
                    )));
                }
                let next_id = mapping.len();
                let id = *mapping.entry(cell.to_string()).or_insert(next_id);
                ids.push(id);
            }
        }
        Ok(ids)
    }
}

/// Builds a `DenseMatrix` from extracted column slices with an optional leading intercept column.
pub fn matrix_from_columns(cols: &[&[f64]], add_const: bool) -> Result<DenseMatrix, SfError> {
    let n_rows = cols.first().map(|c| c.len()).unwrap_or(0);
    if n_rows == 0 {
        return Err(SfError::InvalidInput(
            "cannot build matrix from zero rows".to_string(),
        ));
    }
    for (j, c) in cols.iter().enumerate() {
        if c.len() != n_rows {
            return Err(SfError::InvalidInput(format!(
                "column {j} length {} != expected {n_rows}",
                c.len()
            )));
        }
    }
    let n_cols = cols.len() + usize::from(add_const);
    let mut mat = DenseMatrix::zeros(n_rows, n_cols);
    let offset = usize::from(add_const);
    if add_const {
        for r in 0..n_rows {
            mat.set(r, 0, 1.0);
        }
    }
    for (j, col) in cols.iter().enumerate() {
        for (r, &v) in col.iter().enumerate() {
            mat.set(r, offset + j, v);
        }
    }
    Ok(mat)
}
