//! Bounds-checked little-endian reading for untrusted bytes.

/// A cursor over a byte slice. Every read checks the remaining length and
/// returns an error message instead of panicking.
#[derive(Debug)]
pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

type R<T> = Result<T, String>;

impl<'a> Reader<'a> {
    /// Start reading at the beginning of `buf`.
    #[must_use]
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// Bytes not yet read.
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    /// Whether everything has been read.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.remaining() == 0
    }

    /// Take the next `n` bytes.
    ///
    /// # Errors
    /// Fails when fewer than `n` bytes remain.
    pub fn bytes(&mut self, n: usize) -> R<&'a [u8]> {
        if n > self.remaining() {
            return Err(format!(
                "unexpected end of data: wanted {n} bytes, {} left",
                self.remaining()
            ));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn array<const N: usize>(&mut self) -> R<[u8; N]> {
        let mut a = [0u8; N];
        a.copy_from_slice(self.bytes(N)?);
        Ok(a)
    }

    /// Read one byte.
    ///
    /// # Errors
    /// Fails at the end of the data.
    pub fn u8(&mut self) -> R<u8> {
        Ok(self.array::<1>()?[0])
    }

    /// Read a little-endian `u16`.
    ///
    /// # Errors
    /// Fails at the end of the data.
    pub fn u16(&mut self) -> R<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    /// Read a little-endian `u32`.
    ///
    /// # Errors
    /// Fails at the end of the data.
    pub fn u32(&mut self) -> R<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    /// Read a little-endian `u64`.
    ///
    /// # Errors
    /// Fails at the end of the data.
    pub fn u64(&mut self) -> R<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    /// Read a little-endian `i64`.
    ///
    /// # Errors
    /// Fails at the end of the data.
    pub fn i64(&mut self) -> R<i64> {
        Ok(i64::from_le_bytes(self.array()?))
    }

    /// Read a little-endian `f32`.
    ///
    /// # Errors
    /// Fails at the end of the data.
    pub fn f32(&mut self) -> R<f32> {
        Ok(f32::from_le_bytes(self.array()?))
    }

    /// Read `n` little-endian `f32` values. The length is checked against the
    /// data left before anything is allocated.
    ///
    /// # Errors
    /// Fails when the data is too short.
    pub fn f32s(&mut self, n: usize) -> R<Vec<f32>> {
        let raw = self.bytes(n.checked_mul(4).ok_or("length overflow")?)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }
}

/// Append a little-endian `f32` slice.
pub fn put_f32s(out: &mut Vec<u8>, v: &[f32]) {
    out.reserve(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}
