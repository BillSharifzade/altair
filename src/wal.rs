//! The write-ahead log.
//!
//! A log file is a 24-byte header followed by records. A record is a
//! [`frame`](crate::frame) whose payload is `[seq: u64 LE][operations]`.
//! Sequence numbers start at the `first_seq` in the header and rise by one.
//!
//! On recovery the log is read up to the first record that is incomplete or
//! fails its checksum. If nothing valid follows that point, it was a torn
//! write and the tail is cut off. If valid records do follow, the damage is
//! in the middle of the log and recovery refuses to guess.

use crate::attrs::{self, Attrs};
use crate::codec::{Reader, put_f32s};
use crate::error::{Error, Result};
use crate::frame;
use crate::limits::{MAX_BATCH, MAX_ID};
use crate::metric::validate_vector;
use parking_lot::{Condvar, Mutex};
use std::io;
use std::sync::Arc;

const MAGIC: &[u8; 8] = b"ALTAIRWL";
const VERSION: u32 = 1;
/// Size of the file header.
pub const FILE_HEADER: usize = 24;

const OP_UPSERT: u8 = 1;
const OP_DELETE: u8 = 2;

/// One change to the database.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    /// Insert or replace an item.
    Upsert {
        /// Item id.
        id: u64,
        /// The vector as sent by the client.
        vector: Vec<f32>,
        /// Metadata.
        attrs: Attrs,
    },
    /// Remove an item.
    Delete {
        /// Item id.
        id: u64,
    },
}

/// Encode a batch of operations as a record body.
#[must_use]
pub fn encode_ops(ops: &[Op]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + ops.len() * 64);
    out.extend_from_slice(&(ops.len() as u32).to_le_bytes());
    for op in ops {
        match op {
            Op::Upsert {
                id,
                vector,
                attrs: a,
            } => {
                out.push(OP_UPSERT);
                out.extend_from_slice(&id.to_le_bytes());
                put_f32s(&mut out, vector);
                attrs::encode(a, &mut out);
            }
            Op::Delete { id } => {
                out.push(OP_DELETE);
                out.extend_from_slice(&id.to_le_bytes());
            }
        }
    }
    out
}

/// Decode a record body, checking every field as untrusted.
///
/// # Errors
/// Returns a description of the first problem.
pub fn decode_ops(body: &[u8], dim: usize) -> std::result::Result<Vec<Op>, String> {
    let mut r = Reader::new(body);
    let n = r.u32()? as usize;
    if n > MAX_BATCH {
        return Err(format!("{n} operations in one record"));
    }
    let mut ops = Vec::with_capacity(n.min(1024));
    for _ in 0..n {
        let tag = r.u8()?;
        let id = r.u64()?;
        if id > MAX_ID {
            return Err(format!("id {id} is out of range"));
        }
        ops.push(match tag {
            OP_UPSERT => {
                let vector = r.f32s(dim)?;
                validate_vector(&vector, dim).map_err(|e| e.to_string())?;
                Op::Upsert {
                    id,
                    vector,
                    attrs: attrs::decode(&mut r)?,
                }
            }
            OP_DELETE => Op::Delete { id },
            t => return Err(format!("unknown operation {t}")),
        });
    }
    if !r.is_empty() {
        return Err("bytes left over after the last operation".to_owned());
    }
    Ok(ops)
}

/// The file header for a log whose first record has sequence number `first_seq`.
#[must_use]
pub fn file_header(first_seq: u64) -> Vec<u8> {
    let mut h = Vec::with_capacity(FILE_HEADER);
    h.extend_from_slice(MAGIC);
    h.extend_from_slice(&VERSION.to_le_bytes());
    h.extend_from_slice(&first_seq.to_le_bytes());
    let crc = frame::checksum(&h);
    h.extend_from_slice(&crc.to_le_bytes());
    h
}

/// A record found in a log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    /// Sequence number.
    pub seq: u64,
    /// Byte range of the operations within the file.
    pub body: std::ops::Range<usize>,
}

/// What a scan of a log file found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Scan {
    /// Sequence number of the first record the file may hold.
    pub first_seq: u64,
    /// Intact records, in order.
    pub records: Vec<Record>,
    /// Length of the intact prefix; anything after it is a torn tail.
    pub valid_len: usize,
}

/// Parse the frame at `pos` if it is intact. Returns the payload range and the next position.
fn frame_at(bytes: &[u8], pos: usize) -> Option<(std::ops::Range<usize>, usize)> {
    let head = bytes.get(pos..pos + frame::HEADER)?;
    let len = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
    let crc = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
    if !(8..=frame::MAX_PAYLOAD).contains(&len) {
        return None;
    }
    let start = pos + frame::HEADER;
    let payload = bytes.get(start..start.checked_add(len)?)?;
    (frame::checksum(payload) == crc).then_some((start..start + len, start + len))
}

/// Read the intact prefix of a log file.
///
/// # Errors
/// Returns [`Error::Corrupt`] if the header is bad, or if a damaged record is
/// followed by intact ones (so cutting there would drop acknowledged writes).
pub fn scan(bytes: &[u8]) -> Result<Scan> {
    scan_with(bytes, true)
}

/// Like [`scan`], but stops at the first damaged record even if intact ones follow.
/// Used only by the explicit repair command, which discards everything after that point.
///
/// # Errors
/// Returns [`Error::Corrupt`] if the file header is bad.
pub fn scan_prefix(bytes: &[u8]) -> Result<Scan> {
    scan_with(bytes, false)
}

fn scan_with(bytes: &[u8], strict: bool) -> Result<Scan> {
    let bad = |d: String| Error::corrupt("write-ahead log", d);
    if bytes.len() < FILE_HEADER {
        return Err(bad(format!(
            "{} bytes, shorter than the {FILE_HEADER}-byte header",
            bytes.len()
        )));
    }
    if &bytes[..8] != MAGIC {
        return Err(bad(
            "wrong magic bytes; this is not an altair log".to_owned()
        ));
    }
    if frame::checksum(&bytes[..20]).to_le_bytes() != bytes[20..24] {
        return Err(bad("the file header fails its checksum".to_owned()));
    }
    let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if version != VERSION {
        return Err(bad(format!(
            "format version {version}, this build reads {VERSION}"
        )));
    }
    let first_seq = u64::from_le_bytes([
        bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19],
    ]);
    let mut records = Vec::new();
    let mut pos = FILE_HEADER;
    let mut next_seq = first_seq;
    while pos < bytes.len() {
        let parsed = frame_at(bytes, pos).and_then(|(range, next)| {
            let seq = u64::from_le_bytes(bytes[range.start..range.start + 8].try_into().ok()?);
            (seq == next_seq).then_some((seq, range.start + 8..range.end, next))
        });
        match parsed {
            Some((seq, body, next)) => {
                records.push(Record { seq, body });
                next_seq = seq + 1;
                pos = next;
            }
            None => {
                // A torn write cannot produce a complete, checksummed record with the wrong number.
                if let Some((range, _)) = frame_at(bytes, pos).filter(|_| strict) {
                    if range.len() >= 8 {
                        return Err(bad(format!(
                            "the record at byte {pos} is intact but out of sequence; the log has lost records"
                        )));
                    }
                }
                // Is there a later record that is intact? Then this is damage, not a torn write.
                for later in (pos + 1..bytes.len()).filter(|_| strict) {
                    if let Some((range, _)) = frame_at(bytes, later) {
                        if range.len() >= 8 {
                            return Err(bad(format!(
                                "the record at byte {pos} is damaged, but an intact record follows at byte {later}; \
                                 refusing to discard acknowledged writes"
                            )));
                        }
                    }
                }
                break;
            }
        }
    }
    Ok(Scan {
        first_seq,
        records,
        valid_len: pos,
    })
}

/// A log file, abstracted so that tests can simulate losing unsynced data.
pub trait LogFile: Send {
    /// Append bytes at the end. The bytes reach the operating system, not necessarily the disk.
    ///
    /// # Errors
    /// Fails if the write does.
    fn append(&mut self, buf: &[u8]) -> io::Result<()>;
    /// A function that makes everything appended so far durable. It may be called from another
    /// thread while more data is being appended.
    ///
    /// # Errors
    /// Fails if the handle cannot be created.
    fn syncer(&self) -> io::Result<Syncer>;
    /// Current length in bytes.
    fn len(&self) -> u64;
}

/// Makes appended data durable.
pub type Syncer = Arc<dyn Fn() -> io::Result<()> + Send + Sync>;

/// When an acknowledged write is on stable storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fsync {
    /// Every write waits for `fdatasync` before it is acknowledged. Writes that arrive
    /// together share one call.
    Always,
    /// Writes are acknowledged once the operating system has them. They survive a crash of
    /// this process but not necessarily a loss of power.
    Never,
}

struct State<F> {
    file: F,
    syncer: Syncer,
    /// Sequence number of the last record appended.
    appended: u64,
    /// Sequence number up to which data is known to be durable.
    synced: u64,
    syncing: bool,
    failed: Option<String>,
}

/// A log shared by writers, with group commit.
pub struct Wal<F: LogFile> {
    state: Mutex<State<F>>,
    done: Condvar,
    mode: Fsync,
}

impl<F: LogFile> std::fmt::Debug for Wal<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Wal")
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

impl<F: LogFile> Wal<F> {
    /// Wrap a log file that holds records up to `last_seq`, all of them already durable.
    ///
    /// # Errors
    /// Fails if the file cannot produce a sync handle.
    pub fn new(file: F, last_seq: u64, mode: Fsync) -> io::Result<Self> {
        let syncer = file.syncer()?;
        Ok(Self {
            state: Mutex::new(State {
                file,
                syncer,
                appended: last_seq,
                synced: last_seq,
                syncing: false,
                failed: None,
            }),
            done: Condvar::new(),
            mode,
        })
    }

    /// Append one record and return its sequence number. Call [`Wal::wait_durable`] before
    /// acknowledging it.
    ///
    /// # Errors
    /// Fails if the write fails; the log is then unusable until reopened.
    pub fn append(&self, body: &[u8]) -> io::Result<u64> {
        let mut st = self.state.lock();
        if let Some(why) = &st.failed {
            return Err(io::Error::other(format!("the log failed earlier: {why}")));
        }
        let seq = st.appended + 1;
        let mut payload = Vec::with_capacity(8 + body.len());
        payload.extend_from_slice(&seq.to_le_bytes());
        payload.extend_from_slice(body);
        let mut buf = Vec::with_capacity(frame::HEADER + payload.len());
        frame::put(&mut buf, &payload);
        if let Err(e) = st.file.append(&buf) {
            st.failed = Some(e.to_string());
            return Err(e);
        }
        st.appended = seq;
        Ok(seq)
    }

    /// Block until record `seq` is as durable as the mode promises.
    ///
    /// # Errors
    /// Fails if the sync fails. The write must then not be acknowledged.
    pub fn wait_durable(&self, seq: u64) -> io::Result<()> {
        if self.mode == Fsync::Never {
            return Ok(());
        }
        let mut st = self.state.lock();
        loop {
            if let Some(why) = &st.failed {
                return Err(io::Error::other(format!("the log failed: {why}")));
            }
            if st.synced >= seq {
                return Ok(());
            }
            if st.syncing {
                self.done.wait(&mut st);
                continue;
            }
            // Become the leader: sync everything appended so far on behalf of all waiters.
            st.syncing = true;
            let (target, syncer) = (st.appended, Arc::clone(&st.syncer));
            drop(st);
            let result = syncer();
            st = self.state.lock();
            st.syncing = false;
            match result {
                Ok(()) => st.synced = st.synced.max(target),
                Err(e) => st.failed = Some(e.to_string()),
            }
            self.done.notify_all();
        }
    }

    /// Sequence number of the last record appended.
    pub fn last_seq(&self) -> u64 {
        self.state.lock().appended
    }

    /// Bytes in the current log file.
    pub fn len(&self) -> u64 {
        self.state.lock().file.len()
    }

    /// Whether the log file holds no bytes. A fresh log still has its header, so this is only
    /// true for a file that has not been initialised.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Switch to a new log file after a checkpoint. Everything up to `last_seq` is in the snapshot,
    /// so waiters for those records are released.
    ///
    /// # Errors
    /// Fails if the new file cannot produce a sync handle.
    pub fn replace_file(&self, file: F, last_seq: u64) -> io::Result<()> {
        let syncer = file.syncer()?;
        let mut st = self.state.lock();
        st.file = file;
        st.syncer = syncer;
        st.appended = last_seq;
        st.synced = last_seq;
        self.done.notify_all();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// A disk that keeps appended bytes in memory and forgets the ones that were never synced.
    #[derive(Default)]
    struct Sim {
        durable: Vec<u8>,
        volatile: Vec<u8>,
    }

    struct SimFile(Arc<Mutex<Sim>>);

    impl LogFile for SimFile {
        fn append(&mut self, buf: &[u8]) -> io::Result<()> {
            self.0.lock().volatile.extend_from_slice(buf);
            Ok(())
        }
        fn syncer(&self) -> io::Result<Syncer> {
            let d = Arc::clone(&self.0);
            Ok(Arc::new(move || {
                let mut s = d.lock();
                let v = std::mem::take(&mut s.volatile);
                s.durable.extend_from_slice(&v);
                Ok(())
            }))
        }
        fn len(&self) -> u64 {
            let s = self.0.lock();
            (s.durable.len() + s.volatile.len()) as u64
        }
    }

    fn body(i: usize, len: usize) -> Vec<u8> {
        (0..len).map(|j| (i * 31 + j) as u8).collect()
    }

    fn sample_log(n: usize) -> (Vec<u8>, Vec<Vec<u8>>) {
        let mut bytes = file_header(1);
        let mut bodies = Vec::new();
        for i in 0..n {
            let b = body(i, 5 + i * 3);
            let mut payload = (i as u64 + 1).to_le_bytes().to_vec();
            payload.extend_from_slice(&b);
            frame::put(&mut bytes, &payload);
            bodies.push(b);
        }
        (bytes, bodies)
    }

    #[test]
    fn a_clean_log_is_read_whole() {
        let (bytes, bodies) = sample_log(6);
        let s = scan(&bytes).unwrap();
        assert_eq!(s.valid_len, bytes.len());
        assert_eq!(s.records.len(), 6);
        for (r, b) in s.records.iter().zip(&bodies) {
            assert_eq!(&bytes[r.body.clone()], b.as_slice());
        }
    }

    #[test]
    fn cutting_the_log_at_every_byte_keeps_exactly_the_whole_records() {
        let (bytes, _) = sample_log(5);
        let ends: Vec<usize> = scan(&bytes)
            .unwrap()
            .records
            .iter()
            .map(|r| r.body.end)
            .collect();
        for cut in FILE_HEADER..=bytes.len() {
            let s = scan(&bytes[..cut]).unwrap();
            let whole = ends.iter().filter(|&&e| e <= cut).count();
            assert_eq!(s.records.len(), whole, "cut at {cut}");
            assert_eq!(
                s.valid_len,
                ends.iter()
                    .copied()
                    .filter(|&e| e <= cut)
                    .max()
                    .unwrap_or(FILE_HEADER)
            );
        }
    }

    #[test]
    fn a_flipped_bit_in_the_last_record_is_a_torn_tail() {
        let (bytes, _) = sample_log(4);
        let s = scan(&bytes).unwrap();
        let last = s.records.last().unwrap().body.clone();
        for pos in (last.start - frame::HEADER - 8)..bytes.len() {
            for bit in 0..8 {
                let mut b = bytes.clone();
                b[pos] ^= 1 << bit;
                let got = scan(&b).unwrap();
                assert_eq!(got.records.len(), 3, "bit {bit} of byte {pos}");
            }
        }
    }

    #[test]
    fn damage_before_intact_records_is_reported_not_trimmed() {
        let (bytes, _) = sample_log(5);
        let s = scan(&bytes).unwrap();
        let mid = s.records[1].body.start + 2;
        let mut b = bytes.clone();
        b[mid] ^= 0x40;
        let err = scan(&b).unwrap_err().to_string();
        assert!(
            err.contains("damaged") && err.contains("intact record follows"),
            "{err}"
        );
    }

    #[test]
    fn a_bad_header_is_an_error() {
        let (bytes, _) = sample_log(1);
        assert!(scan(&bytes[..10]).is_err());
        let mut b = bytes.clone();
        b[0] = b'X';
        assert!(scan(&b).is_err());
        let mut b = bytes.clone();
        b[13] ^= 1;
        assert!(scan(&b).is_err());
    }

    #[test]
    fn a_sequence_gap_ends_the_log() {
        let mut bytes = file_header(1);
        for seq in [1u64, 2, 4] {
            let mut p = seq.to_le_bytes().to_vec();
            p.extend_from_slice(b"x");
            frame::put(&mut bytes, &p);
        }
        // Record 4 follows record 2 with no 3: it cannot be applied, and it is intact, so this is damage.
        assert!(scan(&bytes).is_err());
    }

    proptest! {
        #[test]
        fn scanning_arbitrary_bytes_never_panics(bytes in prop::collection::vec(any::<u8>(), 0..400)) {
            let _ = scan(&bytes);
            let mut with_header = file_header(1);
            with_header.extend_from_slice(&bytes);
            let _ = scan(&with_header);
        }

        #[test]
        fn decoding_arbitrary_operations_never_panics(bytes in prop::collection::vec(any::<u8>(), 0..300), dim in 1usize..6) {
            let _ = decode_ops(&bytes, dim);
        }

        #[test]
        fn operations_round_trip(ops in prop::collection::vec(
            prop_oneof![
                (0u64..1000, prop::collection::vec(-100.0f32..100.0, 3), prop::collection::btree_map("[a-z]{1,5}", any::<i64>(), 0..3))
                    .prop_map(|(id, vector, m)| Op::Upsert {
                        id, vector, attrs: m.into_iter().map(|(k, v)| (k, crate::attrs::Scalar::Int(v))).collect(),
                    }),
                (0u64..1000).prop_map(|id| Op::Delete { id }),
            ], 0..10)
        ) {
            prop_assert_eq!(decode_ops(&encode_ops(&ops), 3).unwrap(), ops);
        }

        /// Crash at a random point of a random history. Whatever was acknowledged (synced)
        /// must be recovered, and recovery must yield an exact prefix of what was appended.
        #[test]
        fn crash_simulation_keeps_everything_acknowledged(
            steps in prop::collection::vec((any::<bool>(), 0usize..40), 1..30),
            keep in 0.0f64..1.0,
        ) {
            let disk = Arc::new(Mutex::new(Sim::default()));
            disk.lock().durable = file_header(1);
            let wal = Wal::new(SimFile(Arc::clone(&disk)), 0, Fsync::Always).unwrap();
            let mut appended: Vec<Vec<u8>> = Vec::new();
            let mut acked = 0usize;
            for (sync, len) in steps {
                let b = body(appended.len(), len);
                let seq = wal.append(&b).unwrap();
                appended.push(b);
                prop_assert_eq!(seq as usize, appended.len());
                if sync {
                    wal.wait_durable(seq).unwrap();
                    acked = appended.len();
                }
            }
            // Crash: the durable part survives, plus an arbitrary prefix of what was not synced.
            let image = {
                let s = disk.lock();
                let extra = (s.volatile.len() as f64 * keep) as usize;
                let mut img = s.durable.clone();
                img.extend_from_slice(&s.volatile[..extra]);
                img
            };
            let found = scan(&image).unwrap();
            prop_assert!(found.records.len() >= acked, "{} acknowledged, {} recovered", acked, found.records.len());
            prop_assert!(found.records.len() <= appended.len());
            for (r, b) in found.records.iter().zip(&appended) {
                prop_assert_eq!(&image[r.body.clone()], b.as_slice());
            }
        }
    }

    #[test]
    fn writers_that_arrive_together_share_syncs() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Counting(Arc<AtomicUsize>, u64);
        impl LogFile for Counting {
            fn append(&mut self, buf: &[u8]) -> io::Result<()> {
                self.1 += buf.len() as u64;
                Ok(())
            }
            fn syncer(&self) -> io::Result<Syncer> {
                let c = Arc::clone(&self.0);
                Ok(Arc::new(move || {
                    c.fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    Ok(())
                }))
            }
            fn len(&self) -> u64 {
                self.1
            }
        }
        let syncs = Arc::new(AtomicUsize::new(0));
        let wal = Wal::new(Counting(Arc::clone(&syncs), 0), 0, Fsync::Always).unwrap();
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..10 {
                        let seq = wal.append(b"x").unwrap();
                        wal.wait_durable(seq).unwrap();
                    }
                });
            }
        });
        let n = syncs.load(Ordering::SeqCst);
        assert!(n >= 10 && n < 80, "{n} syncs for 80 writes");
        assert_eq!(wal.last_seq(), 80);
    }
}
