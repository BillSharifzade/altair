//! Readers and writers for the `.fvecs` format used by the SIFT datasets:
//! each vector is a little-endian `i32` dimension followed by that many `f32`.

use crate::metric::MAX_DIM;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

/// A set of equally long vectors stored flat.
#[derive(Debug, Clone, PartialEq)]
pub struct Vectors {
    /// Components per vector.
    pub dim: usize,
    /// `len() * dim` values.
    pub data: Vec<f32>,
}

impl Vectors {
    /// Number of vectors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len().checked_div(self.dim).unwrap_or(0)
    }

    /// Whether there are no vectors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// The `i`-th vector.
    #[must_use]
    pub fn get(&self, i: usize) -> &[f32] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }
}

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Read up to `limit` vectors.
///
/// # Errors
/// Fails on I/O errors, a dimension that changes or is out of range, or a truncated vector.
pub fn read(path: &Path, limit: usize) -> io::Result<Vectors> {
    let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut out = Vectors {
        dim: 0,
        data: Vec::new(),
    };
    let mut n = 0;
    let mut buf = Vec::new();
    while n < limit {
        let mut d = [0u8; 4];
        match r.read(&mut d[..1])? {
            0 => break,
            _ => r.read_exact(&mut d[1..])?,
        }
        let dim = i32::from_le_bytes(d);
        if dim <= 0 || dim as usize > MAX_DIM {
            return Err(invalid(format!("vector {n} claims dimension {dim}")));
        }
        let dim = dim as usize;
        if n == 0 {
            out.dim = dim;
        } else if dim != out.dim {
            return Err(invalid(format!(
                "vector {n} has dimension {dim}, expected {}",
                out.dim
            )));
        }
        buf.resize(dim * 4, 0);
        r.read_exact(&mut buf)
            .map_err(|e| invalid(format!("vector {n} is cut short: {e}")))?;
        out.data.extend(
            buf.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c)),
        );
        n += 1;
    }
    Ok(out)
}

/// Write vectors in `.fvecs` form.
///
/// # Errors
/// Fails if the file cannot be written.
pub fn write(path: &Path, v: &Vectors) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    for i in 0..v.len() {
        w.write_all(&(v.dim as i32).to_le_bytes())?;
        for x in v.get(i) {
            w.write_all(&x.to_le_bytes())?;
        }
    }
    w.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_respects_the_limit() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.fvecs");
        let v = Vectors {
            dim: 3,
            data: (0..12).map(|x| x as f32).collect(),
        };
        write(&p, &v).unwrap();
        assert_eq!(read(&p, usize::MAX).unwrap(), v);
        assert_eq!(read(&p, 2).unwrap().len(), 2);
    }

    #[test]
    fn damaged_files_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("b.fvecs");
        let v = Vectors {
            dim: 3,
            data: vec![1.0; 6],
        };
        write(&p, &v).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        std::fs::write(&p, &bytes[..bytes.len() - 3]).unwrap();
        assert!(read(&p, usize::MAX).is_err());
        std::fs::write(&p, i32::MAX.to_le_bytes()).unwrap();
        assert!(read(&p, usize::MAX).is_err());
        std::fs::write(&p, (-5i32).to_le_bytes()).unwrap();
        assert!(read(&p, usize::MAX).is_err());
        let mut mixed = bytes.clone();
        mixed[16..20].copy_from_slice(&2i32.to_le_bytes());
        std::fs::write(&p, &mixed).unwrap();
        assert!(read(&p, usize::MAX).is_err());
    }
}
