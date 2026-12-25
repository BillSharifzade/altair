//! The command line.

use crate::attrs::{Attrs, attrs_from_json};
use crate::db::{self, Db, DbConfig, Options};
use crate::error::{Error, Result};
use crate::filter::Filter;
use crate::fvecs;
use crate::index::{SearchOptions, Strategy};
use crate::metric::MetricKind;
use crate::server::{self, ServerConfig};
use crate::style::{self, Style};
use crate::wal::{Fsync, Op};
use clap::{Args, Parser, Subcommand, ValueEnum};
use std::io::{BufRead, IsTerminal, Read, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// A vector search database in a single binary.
#[derive(Debug, Parser)]
#[command(name = "altair", version, about, long_about = None)]
pub struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum MetricArg {
    L2,
    Cosine,
    Dot,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum FsyncArg {
    /// Acknowledge a write after it is on stable storage.
    Always,
    /// Acknowledge after the operating system has it. Survives a process crash, not power loss.
    Never,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum StrategyArg {
    Auto,
    Walk,
    Scan,
}

#[derive(Debug, Args)]
struct DbArgs {
    /// The database directory.
    dir: PathBuf,
    /// When writes are acknowledged.
    #[arg(long, value_enum, default_value = "always")]
    fsync: FsyncArg,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Create an empty database.
    Create {
        /// The database directory; it is created if missing.
        dir: PathBuf,
        /// Components per vector.
        #[arg(long)]
        dim: usize,
        /// Distance function.
        #[arg(long, value_enum, default_value = "l2")]
        metric: MetricArg,
        /// Links per node on upper layers (layer 0 gets twice as many).
        #[arg(long, default_value_t = 16)]
        m: usize,
        /// Candidate-list width while inserting.
        #[arg(long, default_value_t = 128)]
        ef_construction: usize,
        /// Most nodes the database will hold.
        #[arg(long, default_value_t = 10_000_000)]
        max_nodes: usize,
        /// Walk on full vectors only; do not keep 8-bit codes.
        #[arg(long)]
        no_quantize: bool,
    },
    /// Load vectors from a `.fvecs` or JSON Lines file.
    Load {
        #[command(flatten)]
        db: DbArgs,
        /// The file to read: `.fvecs`, or JSON Lines with `{"id":1,"vector":[...],"attrs":{...}}` per line.
        file: PathBuf,
        /// Load at most this many vectors.
        #[arg(long)]
        limit: Option<usize>,
        /// Vectors per write batch.
        #[arg(long, default_value_t = 1000)]
        batch: usize,
        /// Give `.fvecs` vectors the synthetic attributes s2, s10, s100 and s1000.
        #[arg(long)]
        demo_attrs: bool,
    },
    /// Search for the nearest vectors.
    Search {
        #[command(flatten)]
        db: DbArgs,
        /// The query as comma-separated numbers.
        #[arg(long, conflicts_with = "like")]
        vector: Option<String>,
        /// Use the stored vector with this id as the query.
        #[arg(long)]
        like: Option<u64>,
        /// Results wanted.
        #[arg(short, default_value_t = 10)]
        k: usize,
        /// Candidate-list width; larger is slower and more accurate.
        #[arg(long)]
        ef: Option<usize>,
        /// A JSON filter, for example '{"s10": 0}'.
        #[arg(long)]
        filter: Option<String>,
        /// How a filtered search is carried out.
        #[arg(long, value_enum, default_value = "auto")]
        strategy: StrategyArg,
        /// Show attributes next to each hit.
        #[arg(long)]
        attrs: bool,
    },
    /// Show what a database holds, and with --check verify every checksum.
    Info {
        /// The database directory.
        dir: PathBuf,
        /// Read the snapshot and log without modifying them, and verify them.
        #[arg(long)]
        check: bool,
    },
    /// Serve the HTTP API and the walk visualiser.
    Serve {
        #[command(flatten)]
        db: DbArgs,
        /// Address to listen on. Anything but a loopback address needs a token.
        #[arg(long, default_value = "127.0.0.1:7700")]
        addr: SocketAddr,
        /// File holding the bearer token; the `ALTAIR_TOKEN` variable is used if this is not given.
        #[arg(long)]
        token_file: Option<PathBuf>,
        /// A host name, besides `localhost` and IP addresses, that clients may use in the URL.
        /// Requests with any other `Host` are refused (this blocks DNS rebinding). Repeatable.
        #[arg(long = "allow-host", value_name = "NAME")]
        allow_host: Vec<String>,
        /// Seconds a client may take to send the headers of a request.
        #[arg(long, default_value_t = 10)]
        header_timeout_secs: u64,
        /// Write a snapshot every this many seconds while the log is non-empty (0 turns it off).
        #[arg(long, default_value_t = 0)]
        checkpoint_secs: u64,
    },
    /// Cut a damaged log at its last intact record. Discards everything after it.
    Repair {
        /// The database directory.
        dir: PathBuf,
    },
    /// Measure recall, speed and memory against exact search on a `.fvecs` dataset.
    Bench(crate::bench::Args),
}

fn parse_floats(s: &str) -> Result<Vec<f32>> {
    s.split(',')
        .map(|t| {
            t.trim().parse::<f32>().map_err(|_| {
                Error::invalid(format!(
                    "{t:?} is not a number; give the vector as comma-separated numbers"
                ))
            })
        })
        .collect()
}

fn open(db: &DbArgs) -> Result<(Db, db::RecoveryReport)> {
    let opts = Options {
        fsync: match db.fsync {
            FsyncArg::Always => Fsync::Always,
            FsyncArg::Never => Fsync::Never,
        },
        ..Options::default()
    };
    Db::open(&db.dir, opts)
}

/// Run the command line.
///
/// # Errors
/// Returns the error to show the user.
pub fn run(cli: Cli) -> Result<()> {
    let out = Style::for_stdout();
    match cli.command {
        Command::Create {
            dir,
            dim,
            metric,
            m,
            ef_construction,
            max_nodes,
            no_quantize,
        } => {
            let mut cfg = DbConfig::new(
                dim,
                match metric {
                    MetricArg::L2 => MetricKind::L2,
                    MetricArg::Cosine => MetricKind::Cosine,
                    MetricArg::Dot => MetricKind::Dot,
                },
            );
            cfg.m = m;
            cfg.ef_construction = ef_construction;
            cfg.max_nodes = max_nodes;
            cfg.quantize = !no_quantize;
            Db::create(&dir, &cfg, Options::default())?;
            println!(
                "created {} ({dim} dimensions, {})",
                dir.display(),
                cfg.metric.as_str()
            );
            Ok(())
        }
        Command::Load {
            db,
            file,
            limit,
            batch,
            demo_attrs,
        } => load(&db, &file, limit, batch, demo_attrs, out),
        Command::Search {
            db,
            vector,
            like,
            k,
            ef,
            filter,
            strategy,
            attrs,
        } => {
            let (db, _) = open(&db)?;
            let q = match (vector, like) {
                (Some(v), _) => parse_floats(&v)?,
                (None, Some(id)) => db.get(id).ok_or(Error::NotFound(id))?.0,
                (None, None) => return Err(Error::invalid("give --vector or --like")),
            };
            let filter = filter
                .map(|f| {
                    serde_json::from_str(&f)
                        .map_err(|e| Error::invalid(format!("--filter is not valid JSON: {e}")))
                        .and_then(|v| Filter::from_json(&v))
                })
                .transpose()?;
            let opts = SearchOptions {
                k,
                ef: ef.unwrap_or_else(|| k.max(64)),
                filter,
                strategy: match strategy {
                    StrategyArg::Auto => Strategy::Auto,
                    StrategyArg::Walk => Strategy::Walk,
                    StrategyArg::Scan => Strategy::Scan,
                },
                full_precision: false,
            };
            let t = Instant::now();
            let (hits, stats) = db.search(&q, &opts)?;
            let took = t.elapsed();
            println!("{:>4}  {:>10}  {:>14}", "rank", "id", "distance");
            println!("{}", out.rule(32));
            for (i, h) in hits.iter().enumerate() {
                let extra = if attrs {
                    db.get(h.id)
                        .map(|(_, a)| format!("  {}", out.dim(&format_attrs(&a))))
                        .unwrap_or_default()
                } else {
                    String::new()
                };
                println!("{:>4}  {:>10}  {:>14.4}{extra}", i + 1, h.id, h.distance);
            }
            println!("{}", out.rule(32));
            println!(
                "{}",
                out.dim(&format!(
                    "{} in {:.2?} · {} distance evaluations{}",
                    stats.method.as_str(),
                    took,
                    style::count(stats.evals),
                    stats.matches.map_or(String::new(), |m| format!(
                        " · {} items match the filter",
                        style::count(m)
                    ))
                ))
            );
            Ok(())
        }
        Command::Info { dir, check } => info(&dir, check, out),
        Command::Serve {
            db,
            addr,
            token_file,
            allow_host,
            header_timeout_secs,
            checkpoint_secs,
        } => serve(
            &db,
            addr,
            token_file.as_deref(),
            allow_host,
            header_timeout_secs,
            checkpoint_secs,
        ),
        Command::Repair { dir } => {
            let removed = db::repair(&dir)?;
            println!("{removed} bytes removed from the log");
            Ok(())
        }
        Command::Bench(args) => crate::bench::run(&args, out),
    }
}

fn format_attrs(a: &Attrs) -> String {
    a.iter()
        .map(|(k, v)| match v {
            crate::attrs::Scalar::Int(i) => format!("{k}={i}"),
            crate::attrs::Scalar::Bool(b) => format!("{k}={b}"),
            crate::attrs::Scalar::Str(s) => format!("{k}={s:?}"),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn load(
    db: &DbArgs,
    file: &Path,
    limit: Option<usize>,
    batch: usize,
    demo: bool,
    out: Style,
) -> Result<()> {
    if batch == 0 || batch > crate::limits::MAX_BATCH {
        return Err(Error::invalid(format!(
            "--batch must be between 1 and {}",
            crate::limits::MAX_BATCH
        )));
    }
    let (database, rep) = open(db)?;
    if rep.replayed_records > 0 {
        eprintln!(
            "{}",
            out.dim(&format!("recovered {} log records", rep.replayed_records))
        );
    }
    let limit = limit.unwrap_or(usize::MAX);
    let t = Instant::now();
    let progress = std::io::stderr().is_terminal();
    let mut total = 0usize;
    let mut pending: Vec<Op> = Vec::with_capacity(batch);
    let flush = |pending: &mut Vec<Op>, total: &mut usize| -> Result<()> {
        if pending.is_empty() {
            return Ok(());
        }
        *total += pending.len();
        database.apply(std::mem::take(pending))?;
        if progress {
            eprint!("\r{} loaded", style::count(*total));
        }
        Ok(())
    };
    let is_fvecs = file.extension().is_some_and(|e| e == "fvecs");
    if is_fvecs {
        let v = fvecs::read(file, limit)
            .map_err(|e| Error::io(format!("reading {}", file.display()), e))?;
        if v.dim != database.config().dim {
            return Err(Error::invalid(format!(
                "the file holds {}-dimensional vectors but the database expects {}",
                v.dim,
                database.config().dim
            )));
        }
        for i in 0..v.len() {
            let id = i as u64;
            pending.push(Op::Upsert {
                id,
                vector: v.get(i).to_vec(),
                attrs: if demo {
                    crate::demo::attrs(id)
                } else {
                    Vec::new()
                },
            });
            if pending.len() == batch {
                flush(&mut pending, &mut total)?;
            }
        }
    } else {
        let f = std::fs::File::open(file)
            .map_err(|e| Error::io(format!("opening {}", file.display()), e))?;
        let mut r = std::io::BufReader::new(f);
        let mut line = String::new();
        let mut n = 0usize;
        while total + pending.len() < limit {
            line.clear();
            let read = (&mut r)
                .take(crate::limits::MAX_BODY as u64)
                .read_line(&mut line)
                .map_err(|e| Error::io("reading the file", e))?;
            if read == 0 {
                break;
            }
            n += 1;
            if line.trim().is_empty() {
                continue;
            }
            pending.push(parse_jsonl(&line).map_err(|e| Error::invalid(format!("line {n}: {e}")))?);
            if pending.len() == batch {
                flush(&mut pending, &mut total)?;
            }
        }
    }
    flush(&mut pending, &mut total)?;
    let secs = t.elapsed().as_secs_f64().max(1e-9);
    // Opening from a snapshot is much faster than replaying the log, so leave one behind.
    database.checkpoint()?;
    if progress {
        eprintln!();
    }
    println!(
        "loaded {} vectors in {:.1} s ({} per second)",
        style::count(total),
        secs,
        style::count((total as f64 / secs) as usize)
    );
    Ok(())
}

fn parse_jsonl(line: &str) -> std::result::Result<Op, String> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Row {
        id: u64,
        vector: Vec<f32>,
        #[serde(default)]
        attrs: Option<serde_json::Value>,
    }
    let row: Row = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let attrs = row
        .attrs
        .map_or(Ok(Vec::new()), |a| attrs_from_json(&a))
        .map_err(|e| e.to_string())?;
    Ok(Op::Upsert {
        id: row.id,
        vector: row.vector,
        attrs,
    })
}

fn info(dir: &Path, check: bool, s: Style) -> Result<()> {
    let line = |k: &str, v: String| println!("  {:<14}{v}", s.dim(k));
    println!("{}  {}", s.accent("altair"), dir.display());
    println!("{}", s.rule(52));
    if check {
        let i = db::inspect(dir)?;
        line("dimension", i.config.dim.to_string());
        line("metric", i.config.metric.as_str().to_owned());
        line(
            "snapshot",
            i.snapshot_seq.map_or("none".to_owned(), |q| {
                format!("log position {q}, {} nodes", style::count(i.snapshot_nodes))
            }),
        );
        line(
            "log",
            format!(
                "{} records, {}",
                style::count(i.wal_records),
                style::bytes(i.wal_bytes)
            ),
        );
        if i.wal_tail_bytes > 0 {
            line(
                "torn tail",
                format!("{} bytes, removed at the next open", i.wal_tail_bytes),
            );
        }
        println!("{}", s.rule(52));
        println!("  {}", s.accent("every checksum and structure is intact"));
        return Ok(());
    }
    let (db, rep) = Db::open(dir, Options::default())?;
    let i = db.info();
    let per = i
        .index
        .memory_bytes
        .checked_div(i.index.live)
        .map_or(String::new(), |b| {
            format!("   {} per vector", style::bytes(b as u64))
        });
    line("dimension", i.config.dim.to_string());
    line("metric", i.config.metric.as_str().to_owned());
    line(
        "vectors",
        format!(
            "{}   {} deleted",
            style::count(i.index.live),
            style::count(i.index.deleted)
        ),
    );
    line("layers", i.index.layers.to_string());
    line(
        "graph",
        format!(
            "m={}  ef_construction={}",
            i.config.m, i.config.ef_construction
        ),
    );
    line(
        "quantisation",
        if !i.config.quantize {
            "off".to_owned()
        } else if i.index.quantized {
            "8-bit codes in use".to_owned()
        } else {
            "on, codes not yet trained".to_owned()
        },
    );
    line(
        "memory",
        format!("{}{per}", style::bytes(i.index.memory_bytes as u64)),
    );
    line(
        "snapshot",
        if i.snapshot_bytes > 0 {
            style::bytes(i.snapshot_bytes)
        } else {
            "none".to_owned()
        },
    );
    line(
        "log",
        format!("position {}, {}", i.wal_seq, style::bytes(i.wal_bytes)),
    );
    line("kernels", i.kernels.to_owned());
    if rep.replayed_records > 0 || rep.truncated_bytes > 0 {
        println!("{}", s.rule(52));
        println!(
            "  {}",
            s.dim(&format!(
                "recovery: {} log records replayed, {} torn bytes removed",
                rep.replayed_records, rep.truncated_bytes
            ))
        );
    }
    Ok(())
}

fn read_token(file: Option<&Path>) -> Result<Option<String>> {
    let raw = match file {
        Some(p) => Some(
            std::fs::read_to_string(p)
                .map_err(|e| Error::io(format!("reading {}", p.display()), e))?,
        ),
        None => std::env::var("ALTAIR_TOKEN").ok(),
    };
    let Some(raw) = raw else { return Ok(None) };
    let t = raw.trim().to_owned();
    if t.len() < 16 {
        return Err(Error::invalid(
            "the token must be at least 16 characters long",
        ));
    }
    Ok(Some(t))
}

fn serve(
    db: &DbArgs,
    addr: SocketAddr,
    token_file: Option<&Path>,
    allow_host: Vec<String>,
    header_timeout_secs: u64,
    checkpoint_secs: u64,
) -> Result<()> {
    let token = read_token(token_file)?;
    if !addr.ip().is_loopback() && token.is_none() {
        return Err(Error::invalid(format!(
            "{addr} is not a loopback address, and the API has no other protection; \
             set a token with --token-file or ALTAIR_TOKEN, or listen on 127.0.0.1"
        )));
    }
    let (database, rep) = open(db)?;
    let database = Arc::new(database);
    let mut cfg = ServerConfig::new(addr);
    cfg.token = token;
    cfg.allowed_hosts = allow_host.iter().map(|h| h.to_ascii_lowercase()).collect();
    cfg.header_timeout = Duration::from_secs(header_timeout_secs.max(1));
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(cfg.max_inflight)
        .enable_all()
        .build()
        .map_err(|e| Error::io("starting the runtime", e))?;
    let s = Style::for_stderr();
    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .map_err(|e| Error::io(format!("binding {addr}"), e))?;
        let info = database.info();
        eprintln!(
            "{} {}  http://{}",
            s.accent("altair"),
            env!("CARGO_PKG_VERSION"),
            listener
                .local_addr()
                .map_err(|e| Error::io("reading the address", e))?
        );
        eprintln!(
            "{}",
            s.dim(&format!(
                "{} vectors · {} dims · {} · {} · fsync {} · auth {}{}",
                style::count(info.index.live),
                info.config.dim,
                info.config.metric.as_str(),
                info.kernels,
                if matches!(info.fsync, Fsync::Always) {
                    "always"
                } else {
                    "never"
                },
                if cfg.token.is_some() { "on" } else { "off" },
                if rep.replayed_records > 0 {
                    format!(" · replayed {} log records", rep.replayed_records)
                } else {
                    String::new()
                },
            ))
        );
        let stop = async {
            use tokio::signal::unix::{SignalKind, signal};
            let (Ok(mut term), Ok(mut int)) = (
                signal(SignalKind::terminate()),
                signal(SignalKind::interrupt()),
            ) else {
                std::future::pending::<()>().await;
                return;
            };
            tokio::select! { _ = term.recv() => {}, _ = int.recv() => {} }
        };
        if checkpoint_secs > 0 {
            let d = Arc::clone(&database);
            tokio::spawn(async move {
                let mut tick = tokio::time::interval(Duration::from_secs(checkpoint_secs));
                tick.tick().await;
                loop {
                    tick.tick().await;
                    let d = Arc::clone(&d);
                    let _ = tokio::task::spawn_blocking(move || {
                        if d.info().wal_bytes > crate::wal::FILE_HEADER as u64 {
                            let _ = d.checkpoint();
                        }
                    })
                    .await;
                }
            });
        }
        server::serve(Arc::clone(&database), cfg, listener, stop)
            .await
            .map_err(|e| Error::io("serving", e))?;
        eprintln!("{}", s.dim("shutting down; writing a snapshot"));
        let d = Arc::clone(&database);
        tokio::task::spawn_blocking(move || d.checkpoint())
            .await
            .map_err(|_| Error::invalid("the shutdown snapshot panicked"))??;
        Ok(())
    })
}

/// Entry point used by `main`; prints errors and returns the exit code.
pub fn main() -> std::process::ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            let _ = std::io::stdout().flush();
            eprintln!("error: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
