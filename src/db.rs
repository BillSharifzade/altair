//! A database directory: an index, a write-ahead log and snapshots.
//!
//! ```text
//! dir/
//!   LOCK          held for as long as the database is open
//!   config.json   dimension, metric and graph parameters
//!   snapshot.alt  last checkpoint (absent until the first)
//!   wal.log       every change since the checkpoint
//! ```
//!
//! A write is validated, appended to the log, applied to the index, and only
//! then acknowledged, after the log has been synced (see [`Fsync`]).
//! Recovery loads the snapshot and replays the log records after it.

use crate::attrs::Attrs;
use crate::error::{Error, Result};
use crate::index::{Config, Hit, Index, IndexStats, SearchOptions, SearchStats, Trace, Upsert};
use crate::limits::{MAX_BATCH, MAX_ID};
use crate::metric::{Builtin, MetricKind, validate_vector};
use crate::wal::{self, Fsync, LogFile, Op, Syncer, Wal};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

const CONFIG: &str = "config.json";
const SNAPSHOT: &str = "snapshot.alt";
const WAL: &str = "wal.log";
const LOCK: &str = "LOCK";
/// Batches of at least this many inserts are applied by several threads.
const PARALLEL_FROM: usize = 64;

/// What `config.json` holds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DbConfig {
    /// File format generation.
    pub format: u32,
    /// Components per vector.
    pub dim: usize,
    /// Distance function.
    pub metric: MetricKind,
    /// Links per node on upper layers.
    pub m: usize,
    /// Candidate-list width while inserting.
    pub ef_construction: usize,
    /// Most nodes the index may hold.
    pub max_nodes: usize,
    /// Use 8-bit codes during the walk.
    pub quantize: bool,
}

impl DbConfig {
    /// Defaults for the given dimension and metric.
    #[must_use]
    pub fn new(dim: usize, metric: MetricKind) -> Self {
        let c = Config::new(dim);
        Self {
            format: 1,
            dim,
            metric,
            m: c.m,
            ef_construction: c.ef_construction,
            max_nodes: c.max_nodes,
            quantize: c.quantize,
        }
    }

    fn index_config(&self) -> Config {
        Config {
            dim: self.dim,
            m: self.m,
            ef_construction: self.ef_construction,
            max_nodes: self.max_nodes,
            quantize: self.quantize,
        }
    }
}

/// Run-time choices that are not stored with the data.
#[derive(Debug, Clone)]
pub struct Options {
    /// When writes are acknowledged.
    pub fsync: Fsync,
    /// Take a checkpoint when the log grows past this many bytes.
    pub checkpoint_bytes: u64,
    /// Threads used for large batches and compaction.
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            fsync: Fsync::Always,
            checkpoint_bytes: 64 << 20,
            threads: std::thread::available_parallelism().map_or(2, |n| n.get().min(8)),
        }
    }
}

/// What opening the database did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecoveryReport {
    /// Log position covered by the snapshot, 0 if there was none.
    pub snapshot_seq: u64,
    /// Log records applied on top of it.
    pub replayed_records: usize,
    /// Operations in those records.
    pub replayed_ops: usize,
    /// Bytes of torn tail removed from the log.
    pub truncated_bytes: u64,
}

/// What a batch did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Outcome {
    /// Items inserted or replaced.
    pub upserted: usize,
    /// Of those, how many replaced an existing item.
    pub replaced: usize,
    /// Items removed.
    pub deleted: usize,
    /// Log position of the record, which is durable by the time this is returned.
    pub seq: u64,
}

/// A summary for `info`.
#[derive(Debug, Clone)]
pub struct Info {
    /// Stored configuration.
    pub config: DbConfig,
    /// Index counts.
    pub index: IndexStats,
    /// Last log record written.
    pub wal_seq: u64,
    /// Bytes in the log file.
    pub wal_bytes: u64,
    /// Size of the snapshot file, 0 if none.
    pub snapshot_bytes: u64,
    /// When writes are acknowledged.
    pub fsync: Fsync,
    /// Distance kernels in use.
    pub kernels: &'static str,
}

/// An open database.
#[derive(Debug)]
pub struct Db {
    dir: PathBuf,
    _lock: DirLock,
    cfg: DbConfig,
    opts: Options,
    index: Index<Builtin>,
    wal: Wal<FileLog>,
    /// Serialises writes so that log order equals apply order.
    gate: Mutex<()>,
    failed: AtomicBool,
}

/// A log file on disk.
#[derive(Debug)]
pub struct FileLog {
    file: File,
    len: u64,
}

impl LogFile for FileLog {
    fn append(&mut self, buf: &[u8]) -> io::Result<()> {
        self.file.write_all(buf)?;
        self.len += buf.len() as u64;
        Ok(())
    }

    fn syncer(&self) -> io::Result<Syncer> {
        let f = self.file.try_clone()?;
        Ok(Arc::new(move || {
            hit(Step::LogSync)?;
            f.sync_data()
        }))
    }

    fn len(&self) -> u64 {
        self.len
    }
}

/// Places where the tests make the database fail, to check that nothing acknowledged is lost.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    SnapshotWrite,
    SnapshotRename,
    SnapshotDirSync,
    LogPrepare,
    LogRename,
    LogDirSync,
    LogSync,
}

#[cfg(test)]
thread_local! {
    static FAULT: std::cell::Cell<Option<Step>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn hit(step: Step) -> io::Result<()> {
    if FAULT.get() == Some(step) {
        Err(io::Error::other(format!("injected failure at {step:?}")))
    } else {
        Ok(())
    }
}

#[cfg(not(test))]
#[inline(always)]
#[allow(clippy::unnecessary_wraps)]
fn hit(_: Step) -> io::Result<()> {
    Ok(())
}

fn ioe(context: impl Into<String>) -> impl FnOnce(io::Error) -> Error {
    let c = context.into();
    move |e| Error::io(c, e)
}

fn sync_dir(dir: &Path) -> Result<()> {
    File::open(dir)
        .and_then(|d| d.sync_all())
        .map_err(ioe(format!("syncing directory {}", dir.display())))
}

/// Write `bytes` to `path` so that either the old or the new content is there after a crash.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension("tmp");
    let mut f = File::create(&tmp).map_err(ioe(format!("creating {}", tmp.display())))?;
    f.write_all(bytes)
        .map_err(ioe(format!("writing {}", tmp.display())))?;
    f.sync_all()
        .map_err(ioe(format!("syncing {}", tmp.display())))?;
    fs::rename(&tmp, path).map_err(ioe(format!("renaming {} into place", tmp.display())))?;
    path.parent().map_or(Ok(()), sync_dir)
}

/// A new log file that is complete and synced under a temporary name. Everything that can fail
/// short of the rename has been done, so installing it changes nothing if it fails.
struct PreparedLog {
    tmp: PathBuf,
    path: PathBuf,
    log: FileLog,
    syncer: Syncer,
}

impl PreparedLog {
    /// Move the file to its final name. On failure the old log is untouched.
    fn install(self) -> Result<(FileLog, Syncer)> {
        let renamed = hit(Step::LogRename).and_then(|()| fs::rename(&self.tmp, &self.path));
        if let Err(e) = renamed {
            let _ = fs::remove_file(&self.tmp);
            return Err(Error::io("renaming the new log into place", e));
        }
        Ok((self.log, self.syncer))
    }
}

impl FileLog {
    /// Write a log file holding only its header, durably, under a temporary name, and open it for
    /// appending.
    fn prepare(path: &Path, first_seq: u64) -> Result<PreparedLog> {
        let header = wal::file_header(first_seq);
        let tmp = path.with_extension("tmp");
        hit(Step::LogPrepare).map_err(ioe("creating the new log"))?;
        let _ = fs::remove_file(&tmp);
        let mut file = OpenOptions::new()
            .create_new(true)
            .append(true)
            .open(&tmp)
            .map_err(ioe(format!("creating {}", tmp.display())))?;
        file.write_all(&header)
            .map_err(ioe("writing the log header"))?;
        file.sync_all().map_err(ioe("syncing the log header"))?;
        let log = Self {
            file,
            len: header.len() as u64,
        };
        let syncer = log.syncer().map_err(ioe("duplicating the log handle"))?;
        Ok(PreparedLog {
            tmp,
            path: path.to_owned(),
            log,
            syncer,
        })
    }

    /// Create a log file holding only its header, durably.
    fn create(path: &Path, first_seq: u64) -> Result<Self> {
        let (log, _) = Self::prepare(path, first_seq)?.install()?;
        path.parent().map_or(Ok(()), sync_dir)?;
        Ok(log)
    }

    fn open(path: &Path, keep: u64) -> Result<Self> {
        let file = OpenOptions::new()
            .append(true)
            .open(path)
            .map_err(ioe(format!("opening {}", path.display())))?;
        let cur = file.metadata().map_err(ioe("reading the log size"))?.len();
        if cur != keep {
            file.set_len(keep)
                .map_err(ioe("cutting the torn tail off the log"))?;
            file.sync_all().map_err(ioe("syncing the cut log"))?;
        }
        Ok(Self { file, len: keep })
    }
}

impl Db {
    /// Create a new, empty database in `dir`, which must not hold one already.
    ///
    /// # Errors
    /// Fails if the configuration is out of range, a database exists, or files cannot be written.
    pub fn create(dir: &Path, cfg: &DbConfig, opts: Options) -> Result<Self> {
        cfg.index_config().validate()?;
        create_dir_durably(dir)?;
        if dir.join(CONFIG).exists() {
            return Err(Error::invalid(format!(
                "{} already holds a database",
                dir.display()
            )));
        }
        let lock = take_lock(dir)?;
        FileLog::create(&dir.join(WAL), 1)?;
        let json = serde_json::to_vec_pretty(cfg).map_err(|e| Error::invalid(e.to_string()))?;
        write_atomic(&dir.join(CONFIG), &json)?;
        drop(lock);
        Self::open(dir, opts).map(|(db, _)| db)
    }

    /// Open an existing database, recovering from the snapshot and log.
    ///
    /// # Errors
    /// Fails if the directory holds no database, another process has it open, or the stored data is damaged.
    pub fn open(dir: &Path, opts: Options) -> Result<(Self, RecoveryReport)> {
        let raw = fs::read(dir.join(CONFIG)).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                Error::invalid(format!(
                    "{} holds no altair database (no {CONFIG})",
                    dir.display()
                ))
            } else {
                Error::io(format!("reading {CONFIG}"), e)
            }
        })?;
        let cfg: DbConfig =
            serde_json::from_slice(&raw).map_err(|e| Error::corrupt(CONFIG, e.to_string()))?;
        if cfg.format != 1 {
            return Err(Error::corrupt(
                CONFIG,
                format!("format {} is not supported", cfg.format),
            ));
        }
        cfg.index_config()
            .validate()
            .map_err(|e| Error::corrupt(CONFIG, e.to_string()))?;
        let lock = take_lock(dir)?;
        for stale in [SNAPSHOT, WAL, CONFIG] {
            let _ = fs::remove_file(dir.join(stale).with_extension("tmp"));
        }
        let metric = Builtin::new(cfg.metric);
        let mut report = RecoveryReport::default();

        let snap_path = dir.join(SNAPSHOT);
        let (index, snapshot_seq) = match File::open(&snap_path) {
            Ok(f) => {
                let (ix, seq) =
                    Index::read_snapshot(metric, &mut io::BufReader::with_capacity(1 << 20, f))?;
                if ix.config() != &cfg.index_config() {
                    return Err(Error::corrupt(
                        SNAPSHOT,
                        "its configuration differs from config.json",
                    ));
                }
                (ix, seq)
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                (Index::new(metric, cfg.index_config())?, 0)
            }
            Err(e) => return Err(Error::io("opening the snapshot", e)),
        };
        report.snapshot_seq = snapshot_seq;

        let wal_path = dir.join(WAL);
        let bytes = match fs::read(&wal_path) {
            Ok(b) => Some(b),
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(Error::io("reading the log", e)),
        };
        let mut last_seq = snapshot_seq;
        let file = if let Some(bytes) = bytes {
            let scan = wal::scan(&bytes)?;
            if scan.first_seq > snapshot_seq + 1 {
                return Err(Error::corrupt(
                    "write-ahead log",
                    format!(
                        "it starts at record {} but the snapshot ends at {snapshot_seq}; records are missing",
                        scan.first_seq
                    ),
                ));
            }
            for rec in &scan.records {
                if rec.seq <= snapshot_seq {
                    continue;
                }
                let ops = wal::decode_ops(&bytes[rec.body.clone()], cfg.dim).map_err(|e| {
                    Error::corrupt("write-ahead log", format!("record {}: {e}", rec.seq))
                })?;
                report.replayed_ops += ops.len();
                report.replayed_records += 1;
                apply_to_index(&index, ops, opts.threads)?;
                last_seq = rec.seq;
            }
            report.truncated_bytes = (bytes.len() - scan.valid_len) as u64;
            let log_last = scan.records.last().map_or(scan.first_seq - 1, |r| r.seq);
            if log_last < snapshot_seq {
                FileLog::create(&wal_path, snapshot_seq + 1)?
            } else {
                FileLog::open(&wal_path, scan.valid_len as u64)?
            }
        } else {
            FileLog::create(&wal_path, snapshot_seq + 1)?
        };
        let wal = Wal::new(file, last_seq, opts.fsync).map_err(ioe("preparing the log"))?;
        let db = Self {
            dir: dir.to_owned(),
            _lock: lock,
            cfg,
            opts,
            index,
            wal,
            gate: Mutex::new(()),
            failed: AtomicBool::new(false),
        };
        Ok((db, report))
    }

    /// The stored configuration.
    pub fn config(&self) -> &DbConfig {
        &self.cfg
    }

    /// The index, for reading.
    pub fn index(&self) -> &Index<Builtin> {
        &self.index
    }

    fn check_op(&self, op: &Op) -> Result<()> {
        match op {
            Op::Upsert { id, vector, attrs } => {
                check_id(*id)?;
                validate_vector(vector, self.cfg.dim)?;
                self.index.check_vector(vector)?;
                if attrs.len() > crate::attrs::MAX_ATTRS {
                    return Err(Error::invalid("too many attributes"));
                }
                Ok(())
            }
            Op::Delete { id } => check_id(*id),
        }
    }

    /// Apply a batch atomically and durably.
    ///
    /// # Errors
    /// Fails if any operation is invalid (nothing is applied), the index is full, or the log cannot be written.
    pub fn apply(&self, ops: Vec<Op>) -> Result<Outcome> {
        self.commit(ops, |_| Ok(()))
    }

    /// Delete one item.
    ///
    /// # Errors
    /// Returns [`Error::NotFound`] if there is no such item.
    pub fn delete(&self, id: u64) -> Result<Outcome> {
        self.commit(vec![Op::Delete { id }], |ix| {
            if ix.contains(id) {
                Ok(())
            } else {
                Err(Error::NotFound(id))
            }
        })
    }

    fn commit(
        &self,
        ops: Vec<Op>,
        pre: impl FnOnce(&Index<Builtin>) -> Result<()>,
    ) -> Result<Outcome> {
        if ops.is_empty() {
            return Err(Error::invalid("a batch needs at least one operation"));
        }
        if ops.len() > MAX_BATCH {
            return Err(Error::invalid(format!(
                "a batch may hold at most {MAX_BATCH} operations, got {}",
                ops.len()
            )));
        }
        for (i, op) in ops.iter().enumerate() {
            self.check_op(op).map_err(|e| match e {
                Error::Invalid(m) => Error::Invalid(format!("operation {i}: {m}")),
                Error::Vector(v) => Error::Invalid(format!("operation {i}: {v}")),
                other => other,
            })?;
        }
        let body = wal::encode_ops(&ops);
        let (outcome, seq) = {
            let _gate = self.gate.lock();
            if self.failed.load(Ordering::Acquire) {
                return Err(Error::Failed);
            }
            pre(&self.index)?;
            let inserts = ops
                .iter()
                .filter(|o| matches!(o, Op::Upsert { .. }))
                .count();
            if self.index.node_count() + inserts > self.cfg.max_nodes {
                self.index.compact(self.opts.threads)?;
                let nodes = self.index.node_count();
                if nodes + inserts > self.cfg.max_nodes {
                    return Err(Error::Full {
                        nodes,
                        limit: self.cfg.max_nodes,
                        deleted: 0,
                    });
                }
            }
            let seq = self.wal.append(&body).map_err(|e| {
                self.failed.store(true, Ordering::Release);
                Error::io("appending to the log", e)
            })?;
            let mut outcome =
                apply_to_index(&self.index, ops, self.opts.threads).inspect_err(|_| {
                    self.failed.store(true, Ordering::Release);
                })?;
            outcome.seq = seq;
            self.maintain();
            (outcome, seq)
        };
        self.wal.wait_durable(seq).map_err(|e| {
            self.failed.store(true, Ordering::Release);
            Error::io("syncing the log", e)
        })?;
        Ok(outcome)
    }

    /// Housekeeping after a write, while still holding the write gate.
    fn maintain(&self) {
        let s = self.index.stats();
        if s.deleted >= 1024 && s.deleted * 4 > s.live + s.deleted {
            let _ = self.index.compact(self.opts.threads);
        }
        if self.wal.len() > self.opts.checkpoint_bytes
            && let Err(e) = self.checkpoint_locked()
        {
            eprintln!("altair: automatic checkpoint failed: {e}");
        }
    }

    /// Rebuild the graph without deleted items.
    ///
    /// # Errors
    /// Fails only on an internal error.
    pub fn compact(&self) -> Result<()> {
        let _gate = self.gate.lock();
        self.index.compact(self.opts.threads)
    }

    /// Write a snapshot and start a fresh log. Returns the log position it covers.
    ///
    /// # Errors
    /// Fails if files cannot be written; the previous snapshot and log are then still valid.
    pub fn checkpoint(&self) -> Result<u64> {
        let _gate = self.gate.lock();
        self.checkpoint_locked()
    }

    fn checkpoint_locked(&self) -> Result<u64> {
        if self.failed.load(Ordering::Acquire) {
            return Err(Error::Failed);
        }
        let seq = self.wal.last_seq();
        let snapshot = self.dir.join(SNAPSHOT);
        let tmp = snapshot.with_extension("tmp");
        {
            hit(Step::SnapshotWrite).map_err(ioe("creating the snapshot"))?;
            let f = File::create(&tmp).map_err(ioe(format!("creating {}", tmp.display())))?;
            let mut w = BufWriter::with_capacity(1 << 20, f);
            self.index.write_snapshot(&mut w, seq)?;
            let f = w
                .into_inner()
                .map_err(|e| Error::io("flushing the snapshot", e.into_error()))?;
            f.sync_all().map_err(ioe("syncing the snapshot"))?;
        }
        hit(Step::SnapshotRename)
            .and_then(|()| fs::rename(&tmp, &snapshot))
            .map_err(ioe("renaming the snapshot into place"))?;
        hit(Step::SnapshotDirSync).map_err(ioe("syncing the directory"))?;
        sync_dir(&self.dir)?;
        // The snapshot is in place. Until the log is switched, the old log still holds every
        // record, so a failure up to the rename below leaves a database that is correct as it is.
        let (fresh, syncer) = FileLog::prepare(&self.dir.join(WAL), seq + 1)?.install()?;
        // From here the name `wal.log` belongs to the new file, so the log must follow it; the
        // switch cannot fail.
        self.wal.replace_file(fresh, syncer, seq);
        if let Err(e) = hit(Step::LogDirSync)
            .map_err(ioe("syncing the directory"))
            .and_then(|()| sync_dir(&self.dir))
        {
            // The rename may not survive a power cut. Records written to the new log would then be
            // lost, so promise nothing more.
            self.failed.store(true, Ordering::Release);
            return Err(e);
        }
        Ok(seq)
    }

    /// Search.
    ///
    /// # Errors
    /// Fails for an invalid query or options.
    pub fn search(&self, q: &[f32], opts: &SearchOptions) -> Result<(Vec<Hit>, SearchStats)> {
        self.index.search(q, opts)
    }

    /// Search and record the walk.
    ///
    /// # Errors
    /// Fails for an invalid query or options.
    pub fn search_traced(
        &self,
        q: &[f32],
        opts: &SearchOptions,
    ) -> Result<(Vec<Hit>, SearchStats, Trace)> {
        self.index.search_traced(q, opts)
    }

    /// One item's vector and attributes.
    pub fn get(&self, id: u64) -> Option<(Vec<f32>, Attrs)> {
        self.index.get(id)
    }

    /// Counts, sizes and settings.
    pub fn info(&self) -> Info {
        Info {
            config: self.cfg.clone(),
            index: self.index.stats(),
            wal_seq: self.wal.last_seq(),
            wal_bytes: self.wal.len(),
            snapshot_bytes: fs::metadata(self.dir.join(SNAPSHOT)).map_or(0, |m| m.len()),
            fsync: self.opts.fsync,
            kernels: self.index.metric().kernels().name,
        }
    }
}

fn check_id(id: u64) -> Result<()> {
    if id > MAX_ID {
        return Err(Error::invalid(format!(
            "id {id} is above {MAX_ID}, the largest id that JSON clients can represent exactly"
        )));
    }
    Ok(())
}

/// Create `dir` and any missing parents, and sync the parent of each directory made, so that a
/// power cut soon afterwards cannot lose a directory that later writes were acknowledged in.
fn create_dir_durably(dir: &Path) -> Result<()> {
    let mut missing = Vec::new();
    let mut at = Some(dir);
    while let Some(p) = at.filter(|p| !p.as_os_str().is_empty() && !p.exists()) {
        missing.push(p);
        at = p.parent();
    }
    fs::create_dir_all(dir).map_err(ioe(format!("creating {}", dir.display())))?;
    for made in missing.iter().rev() {
        let parent = made
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        sync_dir(parent)?;
    }
    Ok(())
}

/// The lock on the database directory, released when this is dropped.
///
/// Closing the file is not enough. If another thread is starting a program at that moment, the
/// child holds a copy of every descriptor until it runs `exec`, and the lock lives as long as any
/// copy does. Unlocking releases it at once.
#[derive(Debug)]
struct DirLock(File);

impl Drop for DirLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

fn take_lock(dir: &Path) -> Result<DirLock> {
    let f = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join(LOCK))
        .map_err(ioe("opening the lock file"))?;
    match f.try_lock() {
        Ok(()) => Ok(DirLock(f)),
        Err(fs::TryLockError::WouldBlock) => Err(Error::Locked(dir.display().to_string())),
        Err(fs::TryLockError::Error(e)) => Err(Error::io("locking the database", e)),
    }
}

/// Apply operations to the index. Within a batch the last operation on an id wins; the
/// inserts of distinct ids are independent and run in parallel when there are many.
fn apply_to_index(index: &Index<Builtin>, ops: Vec<Op>, threads: usize) -> Result<Outcome> {
    let last: std::collections::HashMap<u64, usize> = ops
        .iter()
        .enumerate()
        .map(|(i, op)| (op_id(op), i))
        .collect();
    let mut out = Outcome::default();
    let mut inserts = Vec::new();
    for (i, op) in ops.into_iter().enumerate() {
        if last.get(&op_id(&op)) != Some(&i) {
            continue;
        }
        match op {
            Op::Delete { id } => out.deleted += usize::from(index.delete(id)),
            Op::Upsert { id, vector, attrs } => {
                out.replaced += usize::from(index.contains(id));
                inserts.push(Upsert { id, vector, attrs });
            }
        }
    }
    out.upserted = inserts.len();
    match inserts.len() {
        0 => {}
        n if n < PARALLEL_FROM => {
            for i in &inserts {
                index.upsert(i.id, &i.vector, &i.attrs)?;
            }
        }
        _ => index.upsert_many(&inserts, threads)?,
    }
    Ok(out)
}

fn op_id(op: &Op) -> u64 {
    match op {
        Op::Upsert { id, .. } | Op::Delete { id } => *id,
    }
}

/// What a read-only check of a database directory found.
#[derive(Debug, Clone)]
pub struct Inspection {
    /// Stored configuration.
    pub config: DbConfig,
    /// Log position of the snapshot, if there is one.
    pub snapshot_seq: Option<u64>,
    /// Items stored in the snapshot (live and deleted).
    pub snapshot_nodes: usize,
    /// Intact records in the log.
    pub wal_records: usize,
    /// Bytes after the intact records.
    pub wal_tail_bytes: u64,
    /// Total size of the log.
    pub wal_bytes: u64,
}

/// Check every checksum and structure in a database directory without modifying anything.
///
/// # Errors
/// Returns the first thing found to be wrong.
pub fn inspect(dir: &Path) -> Result<Inspection> {
    let raw = fs::read(dir.join(CONFIG)).map_err(ioe(format!("reading {CONFIG}")))?;
    let config: DbConfig =
        serde_json::from_slice(&raw).map_err(|e| Error::corrupt(CONFIG, e.to_string()))?;
    let (mut snapshot_seq, mut snapshot_nodes) = (None, 0);
    if let Ok(f) = File::open(dir.join(SNAPSHOT)) {
        let (ix, seq) =
            Index::read_snapshot(Builtin::new(config.metric), &mut io::BufReader::new(f))?;
        snapshot_seq = Some(seq);
        let s = ix.stats();
        snapshot_nodes = s.live + s.deleted;
    }
    let bytes = fs::read(dir.join(WAL)).map_err(ioe("reading the log"))?;
    let scan = wal::scan(&bytes)?;
    for rec in &scan.records {
        wal::decode_ops(&bytes[rec.body.clone()], config.dim)
            .map_err(|e| Error::corrupt("write-ahead log", format!("record {}: {e}", rec.seq)))?;
    }
    Ok(Inspection {
        config,
        snapshot_seq,
        snapshot_nodes,
        wal_records: scan.records.len(),
        wal_tail_bytes: (bytes.len() - scan.valid_len) as u64,
        wal_bytes: bytes.len() as u64,
    })
}

/// Cut the log at its last intact record, discarding everything after it, including intact
/// records that follow damage. Returns how many bytes were removed.
///
/// # Errors
/// Fails if the log header is unreadable, the database is open elsewhere, or the file cannot be changed.
pub fn repair(dir: &Path) -> Result<u64> {
    let _lock = take_lock(dir)?;
    let path = dir.join(WAL);
    let bytes = fs::read(&path).map_err(ioe("reading the log"))?;
    let scan = wal::scan_prefix(&bytes)?;
    let removed = (bytes.len() - scan.valid_len) as u64;
    if removed > 0 {
        let f = OpenOptions::new()
            .write(true)
            .open(&path)
            .map_err(ioe("opening the log"))?;
        f.set_len(scan.valid_len as u64)
            .map_err(ioe("cutting the log"))?;
        f.sync_all().map_err(ioe("syncing the log"))?;
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attrs::Scalar;
    use crate::testutil::clustered;
    use tempfile::TempDir;

    fn opts() -> Options {
        Options {
            fsync: Fsync::Always,
            checkpoint_bytes: u64::MAX,
            threads: 2,
        }
    }

    fn cfg() -> DbConfig {
        let mut c = DbConfig::new(8, MetricKind::L2);
        c.quantize = false;
        c.ef_construction = 40;
        c
    }

    fn upsert(id: u64, v: &[f32]) -> Op {
        Op::Upsert {
            id,
            vector: v.to_vec(),
            attrs: vec![("n".into(), Scalar::Int(id as i64))],
        }
    }

    fn fill(db: &Db, n: usize) -> Vec<Vec<f32>> {
        let data = clustered(n, 8, 3);
        for chunk in (0..n).collect::<Vec<_>>().chunks(25) {
            db.apply(chunk.iter().map(|&i| upsert(i as u64, &data[i])).collect())
                .unwrap();
        }
        data
    }

    fn assert_holds(db: &Db, data: &[Vec<f32>], range: std::ops::Range<usize>) {
        for i in range {
            let (v, a) = db
                .get(i as u64)
                .unwrap_or_else(|| panic!("id {i} is missing"));
            assert_eq!(v, data[i]);
            assert_eq!(a, vec![("n".to_owned(), Scalar::Int(i as i64))]);
        }
    }

    #[test]
    fn closing_frees_the_directory_while_a_copy_of_the_lock_is_open() {
        let dir = tempfile::tempdir().unwrap();
        drop(Db::create(dir.path(), &cfg(), opts()).unwrap());
        let (db, _) = Db::open(dir.path(), opts()).unwrap();
        // What a program being started by another thread holds for a moment.
        let copy = db._lock.0.try_clone().unwrap();
        assert!(Db::open(dir.path(), opts()).is_err(), "one user at a time");
        drop(db);
        Db::open(dir.path(), opts()).unwrap();
        drop(copy);
    }

    #[test]
    fn data_survives_reopening_with_and_without_a_checkpoint() {
        let dir = TempDir::new().unwrap();
        let db = Db::create(dir.path(), &cfg(), opts()).unwrap();
        let data = fill(&db, 150);
        db.delete(7).unwrap();
        drop(db);
        let (db, rep) = Db::open(dir.path(), opts()).unwrap();
        assert_eq!(
            (rep.snapshot_seq, rep.replayed_records, rep.truncated_bytes),
            (0, 7, 0)
        );
        assert_eq!(db.info().index.live, 149);
        assert!(db.get(7).is_none());
        assert_holds(&db, &data, 8..150);
        let seq = db.checkpoint().unwrap();
        assert_eq!(seq, 7);
        db.apply(vec![upsert(1000, &data[0])]).unwrap();
        drop(db);
        let (db, rep) = Db::open(dir.path(), opts()).unwrap();
        assert_eq!((rep.snapshot_seq, rep.replayed_records), (7, 1));
        assert_eq!(db.info().index.live, 150);
        assert_holds(&db, &data, 8..150);
        assert_eq!(db.get(1000).unwrap().0, data[0]);
        assert!(db.info().snapshot_bytes > 0);
    }

    /// Makes one step fail on this thread until dropped.
    struct Inject;

    impl Inject {
        fn at(step: Step) -> Self {
            FAULT.set(Some(step));
            Self
        }
    }

    impl Drop for Inject {
        fn drop(&mut self) {
            FAULT.set(None);
        }
    }

    /// Reopen after dropping `db` without a clean shutdown and check every id in `acked`.
    fn assert_recovers(dir: &Path, db: Db, data: &[Vec<f32>], acked: &[usize]) {
        drop(db);
        let (db, _) = Db::open(dir, opts()).unwrap();
        for &i in acked {
            assert_holds(&db, data, i..i + 1);
        }
    }

    #[test]
    fn a_failure_at_any_step_of_a_checkpoint_loses_no_acknowledged_write() {
        let steps = [
            (Step::SnapshotWrite, false),
            (Step::SnapshotRename, false),
            (Step::SnapshotDirSync, false),
            (Step::LogPrepare, false),
            (Step::LogRename, false),
            (Step::LogDirSync, true),
        ];
        for (step, poisons) in steps {
            let dir = TempDir::new().unwrap();
            let db = Db::create(dir.path(), &cfg(), opts()).unwrap();
            let data = clustered(80, 8, 3);
            let mut acked: Vec<usize> = (0..40).collect();
            for &i in &acked {
                db.apply(vec![upsert(i as u64, &data[i])]).unwrap();
            }
            {
                let _fault = Inject::at(step);
                assert!(
                    db.checkpoint().is_err(),
                    "{step:?} should fail the checkpoint"
                );
            }
            for (i, v) in data.iter().enumerate().skip(40) {
                match db.apply(vec![upsert(i as u64, v)]) {
                    Ok(_) => acked.push(i),
                    Err(e) => {
                        assert!(poisons, "{step:?}: a write was refused: {e}");
                        assert!(matches!(e, Error::Failed), "{step:?}: {e}");
                    }
                }
            }
            assert_eq!(
                acked.len() == 80,
                !poisons,
                "{step:?}: the database {} writes after the failure",
                if poisons { "accepted" } else { "refused" }
            );
            if !poisons {
                // A later checkpoint works and recovery sees all of it.
                db.checkpoint().unwrap();
                db.apply(vec![upsert(1000, &data[0])]).unwrap();
            }
            assert_recovers(dir.path(), db, &data, &acked);
        }
    }

    #[test]
    fn writes_after_a_failed_log_sync_are_refused_with_their_own_error() {
        let dir = TempDir::new().unwrap();
        let db = Db::create(dir.path(), &cfg(), opts()).unwrap();
        let data = clustered(10, 8, 3);
        db.apply(vec![upsert(0, &data[0])]).unwrap();
        {
            let _fault = Inject::at(Step::LogSync);
            assert!(matches!(
                db.apply(vec![upsert(1, &data[1])]),
                Err(Error::Io { .. })
            ));
        }
        assert!(matches!(
            db.apply(vec![upsert(2, &data[2])]),
            Err(Error::Failed)
        ));
        assert!(matches!(db.delete(0), Err(Error::Failed)));
        assert!(matches!(db.checkpoint(), Err(Error::Failed)));
        // Reads keep working, and what was acknowledged is still there after a restart.
        assert!(db.get(0).is_some());
        assert_recovers(dir.path(), db, &data, &[0]);
    }

    #[test]
    fn create_builds_missing_parent_directories() {
        let dir = TempDir::new().unwrap();
        let nested = dir.path().join("a").join("b").join("db");
        let db = Db::create(&nested, &cfg(), opts()).unwrap();
        drop(db);
        assert!(Db::open(&nested, opts()).is_ok());
    }

    #[test]
    fn a_second_opener_is_refused() {
        let dir = TempDir::new().unwrap();
        let _db = Db::create(dir.path(), &cfg(), opts()).unwrap();
        assert!(matches!(
            Db::open(dir.path(), opts()),
            Err(Error::Locked(_))
        ));
        assert!(matches!(
            Db::create(dir.path(), &cfg(), opts()),
            Err(Error::Invalid(_)) | Err(Error::Locked(_))
        ));
    }

    #[test]
    fn invalid_batches_apply_nothing_and_log_nothing() {
        let dir = TempDir::new().unwrap();
        let db = Db::create(dir.path(), &cfg(), opts()).unwrap();
        let good = upsert(1, &[0.0; 8]);
        for bad in [
            Op::Upsert {
                id: 2,
                vector: vec![f32::NAN; 8],
                attrs: vec![],
            },
            Op::Upsert {
                id: 2,
                vector: vec![0.0; 7],
                attrs: vec![],
            },
            Op::Upsert {
                id: u64::MAX,
                vector: vec![0.0; 8],
                attrs: vec![],
            },
        ] {
            let e = db.apply(vec![good.clone(), bad]).unwrap_err().to_string();
            assert!(e.starts_with("operation 1:") || e.contains("above"), "{e}");
        }
        assert!(db.apply(vec![]).is_err());
        assert!(matches!(db.delete(5), Err(Error::NotFound(5))));
        assert_eq!(db.info().wal_seq, 0);
        assert_eq!(db.info().index.live, 0);
    }

    #[test]
    fn the_last_operation_on_an_id_in_a_batch_wins() {
        let dir = TempDir::new().unwrap();
        let db = Db::create(dir.path(), &cfg(), opts()).unwrap();
        let o = db
            .apply(vec![
                upsert(1, &[1.0; 8]),
                upsert(1, &[2.0; 8]),
                upsert(2, &[3.0; 8]),
                Op::Delete { id: 2 },
            ])
            .unwrap();
        assert_eq!((o.upserted, o.deleted), (1, 0));
        assert_eq!(db.get(1).unwrap().0, vec![2.0; 8]);
        assert!(db.get(2).is_none());
        drop(db);
        let (db, _) = Db::open(dir.path(), opts()).unwrap();
        assert_eq!(db.get(1).unwrap().0, vec![2.0; 8]);
        assert!(db.get(2).is_none());
    }

    #[test]
    fn a_log_cut_at_any_byte_recovers_the_whole_records_before_it() {
        let dir = TempDir::new().unwrap();
        let data = {
            let db = Db::create(dir.path(), &cfg(), opts()).unwrap();
            let d = clustered(12, 8, 5);
            for (i, v) in d.iter().enumerate() {
                db.apply(vec![upsert(i as u64, v)]).unwrap();
            }
            d
        };
        let full = fs::read(dir.path().join(WAL)).unwrap();
        let scan = wal::scan(&full).unwrap();
        let ends: Vec<usize> = scan.records.iter().map(|r| r.body.end).collect();
        for cut in (wal::FILE_HEADER..=full.len())
            .step_by(7)
            .chain([full.len() - 1, full.len()])
        {
            let copy = TempDir::new().unwrap();
            fs::copy(dir.path().join(CONFIG), copy.path().join(CONFIG)).unwrap();
            fs::write(copy.path().join(WAL), &full[..cut]).unwrap();
            let (db, rep) = Db::open(copy.path(), opts()).unwrap();
            let whole = ends.iter().filter(|&&e| e <= cut).count();
            assert_eq!(rep.replayed_records, whole, "cut at {cut}");
            assert_holds(&db, &data, 0..whole);
            assert_eq!(db.info().index.live, whole);
            // The log is usable again: a new write lands after the intact prefix.
            db.apply(vec![upsert(99, &data[0])]).unwrap();
            drop(db);
            let (db, rep) = Db::open(copy.path(), opts()).unwrap();
            assert_eq!(rep.truncated_bytes, 0);
            assert_eq!(db.info().index.live, whole + 1);
        }
    }

    #[test]
    fn garbage_appended_to_the_log_is_cut_off() {
        let dir = TempDir::new().unwrap();
        let data = {
            let db = Db::create(dir.path(), &cfg(), opts()).unwrap();
            fill(&db, 30)
        };
        let mut f = OpenOptions::new()
            .append(true)
            .open(dir.path().join(WAL))
            .unwrap();
        f.write_all(&[0xde, 0xad, 0xbe, 0xef, 1, 2, 3]).unwrap();
        drop(f);
        let (db, rep) = Db::open(dir.path(), opts()).unwrap();
        assert_eq!(rep.truncated_bytes, 7);
        assert_holds(&db, &data, 0..30);
    }

    #[test]
    fn damage_inside_the_log_is_refused_until_repaired() {
        let dir = TempDir::new().unwrap();
        {
            let db = Db::create(dir.path(), &cfg(), opts()).unwrap();
            fill(&db, 100);
        }
        let path = dir.path().join(WAL);
        let mut bytes = fs::read(&path).unwrap();
        let scan = wal::scan(&bytes).unwrap();
        let hit = scan.records[1].body.start + 20;
        bytes[hit] ^= 0x10;
        fs::write(&path, &bytes).unwrap();
        let err = Db::open(dir.path(), opts()).unwrap_err().to_string();
        assert!(err.contains("damaged"), "{err}");
        assert!(inspect(dir.path()).is_err());
        let removed = repair(dir.path()).unwrap();
        assert!(removed > 0);
        let (db, rep) = Db::open(dir.path(), opts()).unwrap();
        assert_eq!(rep.replayed_records, 1);
        assert_eq!(db.info().index.live, 25);
    }

    #[test]
    fn a_crash_between_snapshot_and_log_switch_replays_nothing_twice() {
        let dir = TempDir::new().unwrap();
        let db = Db::create(dir.path(), &cfg(), opts()).unwrap();
        let data = fill(&db, 60);
        db.delete(3).unwrap();
        let old_log = fs::read(dir.path().join(WAL)).unwrap();
        db.checkpoint().unwrap();
        drop(db);
        // The snapshot is in place but the old log is still there, as after a crash before the switch.
        fs::write(dir.path().join(WAL), &old_log).unwrap();
        let (db, rep) = Db::open(dir.path(), opts()).unwrap();
        assert_eq!(rep.replayed_records, 0);
        assert_eq!(db.info().index.live, 59);
        assert!(db.get(3).is_none());
        assert_holds(&db, &data, 4..60);
        db.apply(vec![upsert(500, &data[1])]).unwrap();
        drop(db);
        let (db, _) = Db::open(dir.path(), opts()).unwrap();
        assert_eq!(db.info().index.live, 60);
    }

    #[test]
    fn every_flipped_bit_region_of_a_snapshot_is_detected() {
        let dir = TempDir::new().unwrap();
        {
            let db = Db::create(dir.path(), &cfg(), opts()).unwrap();
            fill(&db, 80);
            db.checkpoint().unwrap();
        }
        let path = dir.path().join(SNAPSHOT);
        let good = fs::read(&path).unwrap();
        for pos in (0..good.len())
            .step_by(good.len() / 150 + 1)
            .chain([good.len() - 1])
        {
            let mut b = good.clone();
            b[pos] ^= 0x01;
            fs::write(&path, &b).unwrap();
            let r = Db::open(dir.path(), opts());
            assert!(
                r.is_err(),
                "a flipped bit at {pos} of {} went unnoticed",
                good.len()
            );
        }
        fs::write(&path, &good[..good.len() - 5]).unwrap();
        assert!(Db::open(dir.path(), opts()).is_err());
        fs::write(&path, &good).unwrap();
        assert!(Db::open(dir.path(), opts()).is_ok());
    }

    #[test]
    fn inspection_reports_without_changing_anything() {
        let dir = TempDir::new().unwrap();
        {
            let db = Db::create(dir.path(), &cfg(), opts()).unwrap();
            fill(&db, 50);
            db.checkpoint().unwrap();
            db.apply(vec![upsert(900, &[1.0; 8])]).unwrap();
        }
        let before = fs::read(dir.path().join(WAL)).unwrap();
        let i = inspect(dir.path()).unwrap();
        assert_eq!(
            (
                i.snapshot_seq,
                i.snapshot_nodes,
                i.wal_records,
                i.wal_tail_bytes
            ),
            (Some(2), 50, 1, 0)
        );
        assert_eq!(before, fs::read(dir.path().join(WAL)).unwrap());
    }

    #[test]
    fn the_log_rolls_into_a_checkpoint_when_it_gets_large() {
        let dir = TempDir::new().unwrap();
        let mut o = opts();
        o.checkpoint_bytes = 4000;
        let db = Db::create(dir.path(), &cfg(), o.clone()).unwrap();
        let data = fill(&db, 100);
        assert!(db.info().snapshot_bytes > 0);
        assert!(db.info().wal_bytes < 8000);
        drop(db);
        let (db, _) = Db::open(dir.path(), o).unwrap();
        assert_holds(&db, &data, 0..100);
    }

    #[test]
    fn heavy_deletion_triggers_compaction() {
        let dir = TempDir::new().unwrap();
        let db = Db::create(dir.path(), &cfg(), opts()).unwrap();
        let data = clustered(1500, 8, 1);
        db.apply((0..1500).map(|i| upsert(i as u64, &data[i])).collect())
            .unwrap();
        db.apply((0..1200).map(|i| Op::Delete { id: i as u64 }).collect())
            .unwrap();
        let s = db.info().index;
        assert_eq!((s.live, s.deleted), (300, 0), "{s:?}");
        let (hits, _) = db.search(&data[1400], &SearchOptions::default()).unwrap();
        assert_eq!(hits[0].id, 1400);
    }
}
