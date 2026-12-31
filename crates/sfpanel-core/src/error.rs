use std::fmt;

/// Error type returned by all operations in `sfpanel-core`.
#[derive(Debug, Clone, PartialEq)]
pub enum SfError {
    /// Invalid input dimension, malformed specification, or mismatched vector lengths.
    InvalidInput(String),
    /// Matrix is singular or not positive definite during decomposition or inversion.
    SingularMatrix(String),
    /// Iterative likelihood optimizer failed to converge or hit invalid parameter space.
    ConvergenceFailure(String),
    /// Numerical overflow, underflow, or non-finite intermediate value encountered.
    NumericalError(String),
    /// JSON or CSV parsing error.
    ParseError(String),
}

impl fmt::Display for SfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::SingularMatrix(msg) => write!(f, "singular matrix: {msg}"),
            Self::ConvergenceFailure(msg) => write!(f, "convergence failure: {msg}"),
            Self::NumericalError(msg) => write!(f, "numerical error: {msg}"),
            Self::ParseError(msg) => write!(f, "parse error: {msg}"),
        }
    }
}

impl std::error::Error for SfError {}
