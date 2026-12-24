//! Length-and-checksum framing shared by the log and snapshots.
//!
//! A frame is `[len: u32 LE][crc32: u32 LE][payload]`, where the checksum
//! covers the payload only.

use std::io::{self, Read, Write};

/// Bytes before the payload.
pub const HEADER: usize = 8;
/// Largest payload a reader will accept.
pub const MAX_PAYLOAD: usize = 96 * 1024 * 1024;

/// Checksum of `payload`.
#[must_use]
pub fn checksum(payload: &[u8]) -> u32 {
    crc32fast::hash(payload)
}

/// Append a frame holding `payload` to `out`.
pub fn put(out: &mut Vec<u8>, payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&checksum(payload).to_le_bytes());
    out.extend_from_slice(payload);
}

/// Write one frame.
///
/// # Errors
/// Fails if the payload is too large or the write fails.
pub fn write<W: Write>(w: &mut W, payload: &[u8]) -> io::Result<()> {
    if payload.len() > MAX_PAYLOAD {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "frame too large",
        ));
    }
    let mut head = [0u8; HEADER];
    head[..4].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    head[4..].copy_from_slice(&checksum(payload).to_le_bytes());
    w.write_all(&head)?;
    w.write_all(payload)
}

/// Why a frame could not be read.
#[derive(Debug)]
pub enum ReadError {
    /// The stream ended inside a frame.
    Truncated,
    /// The length field is larger than allowed.
    TooLarge(usize),
    /// The checksum does not match.
    BadChecksum,
    /// The underlying read failed.
    Io(io::Error),
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadError::Truncated => f.write_str("the data ends in the middle of a frame"),
            ReadError::TooLarge(n) => write!(f, "a frame claims {n} bytes"),
            ReadError::BadChecksum => f.write_str("a frame fails its checksum"),
            ReadError::Io(e) => write!(f, "{e}"),
        }
    }
}

/// Read one frame, or `None` at a clean end of stream.
///
/// # Errors
/// Returns what went wrong; the payload is only returned if its checksum matches.
pub fn read<R: Read>(r: &mut R) -> Result<Option<Vec<u8>>, ReadError> {
    let mut head = [0u8; HEADER];
    let mut got = 0;
    while got < HEADER {
        match r.read(&mut head[got..]) {
            Ok(0) if got == 0 => return Ok(None),
            Ok(0) => return Err(ReadError::Truncated),
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(ReadError::Io(e)),
        }
    }
    let len = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
    let crc = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
    if len > MAX_PAYLOAD {
        return Err(ReadError::TooLarge(len));
    }
    // Read through `take` so a lying length cannot allocate more than the data holds.
    let mut payload = Vec::new();
    match r.take(len as u64).read_to_end(&mut payload) {
        Ok(n) if n == len => {}
        Ok(_) => return Err(ReadError::Truncated),
        Err(e) => return Err(ReadError::Io(e)),
    }
    if checksum(&payload) != crc {
        return Err(ReadError::BadChecksum);
    }
    Ok(Some(payload))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn frames_round_trip(payloads in prop::collection::vec(prop::collection::vec(any::<u8>(), 0..300), 0..8)) {
            let mut buf = Vec::new();
            for p in &payloads { write(&mut buf, p).unwrap(); }
            let mut r = buf.as_slice();
            for p in &payloads { let got = read(&mut r).unwrap(); prop_assert_eq!(got.as_ref(), Some(p)); }
            prop_assert!(read(&mut r).unwrap().is_none());
        }

        #[test]
        fn any_single_flipped_bit_is_caught(payload in prop::collection::vec(any::<u8>(), 1..200), bit in any::<prop::sample::Index>()) {
            let mut buf = Vec::new();
            write(&mut buf, &payload).unwrap();
            let b = bit.index(buf.len() * 8);
            buf[b / 8] ^= 1 << (b % 8);
            prop_assert!(read(&mut buf.as_slice()).map_or(true, |p| p.as_ref() != Some(&payload)));
        }

        #[test]
        fn every_truncation_is_an_error_or_clean_end(payload in prop::collection::vec(any::<u8>(), 0..100), cut in any::<prop::sample::Index>()) {
            let mut buf = Vec::new();
            write(&mut buf, &payload).unwrap();
            let cut = cut.index(buf.len());
            let r = read(&mut &buf[..cut]);
            prop_assert!(matches!(r, Ok(None) | Err(_)));
            if cut > 0 { prop_assert!(r.is_err()); }
        }
    }

    #[test]
    fn a_huge_length_does_not_allocate() {
        let mut buf = vec![0xff, 0xff, 0xff, 0x7f, 0, 0, 0, 0];
        buf.extend_from_slice(&[1, 2, 3]);
        assert!(matches!(
            read(&mut buf.as_slice()),
            Err(ReadError::TooLarge(_))
        ));
        let mut buf = (MAX_PAYLOAD as u32).to_le_bytes().to_vec();
        buf.extend_from_slice(&[0; 4]);
        assert!(matches!(
            read(&mut buf.as_slice()),
            Err(ReadError::Truncated)
        ));
    }
}
