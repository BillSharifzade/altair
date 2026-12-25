//! The HTTP JSON API and the embedded page.
//!
//! Everything arriving over the socket is untrusted: connections, header time,
//! body size, body time and concurrent work are all bounded, and every
//! failure becomes a JSON error with a message the caller can act on.

mod api;

use crate::db::Db;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::Semaphore;

/// Settings of the HTTP server.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Address to listen on.
    pub addr: SocketAddr,
    /// Bearer token required on `/v1/` routes, if any.
    pub token: Option<String>,
    /// Most open connections; further ones are closed at once.
    pub max_connections: usize,
    /// Most requests being worked on at once; further ones get 503.
    pub max_inflight: usize,
    /// Host names, besides `localhost` and IP addresses, accepted in the `Host` header.
    pub allowed_hosts: Vec<String>,
    /// Time a client has to send a request's headers.
    pub header_timeout: Duration,
    /// Time a client has to send a request's body.
    pub body_timeout: Duration,
    /// Largest accepted request body, in bytes.
    pub max_body: usize,
}

impl ServerConfig {
    /// Defaults, bound to `addr`.
    #[must_use]
    pub fn new(addr: SocketAddr) -> Self {
        Self {
            addr,
            token: None,
            allowed_hosts: Vec::new(),
            max_connections: 256,
            max_inflight: 32,
            header_timeout: Duration::from_secs(10),
            body_timeout: Duration::from_secs(30),
            max_body: crate::limits::MAX_BODY,
        }
    }
}

pub(crate) struct State {
    pub db: Arc<Db>,
    pub cfg: ServerConfig,
    pub inflight: Arc<Semaphore>,
}

/// Run the server until `shutdown` completes. The listener must already be bound.
///
/// # Errors
/// Never fails once running; transient accept errors are retried.
pub async fn serve(
    db: Arc<Db>,
    cfg: ServerConfig,
    listener: TcpListener,
    shutdown: impl std::future::Future<Output = ()>,
) -> std::io::Result<()> {
    let conns = Arc::new(Semaphore::new(cfg.max_connections));
    let header_timeout = cfg.header_timeout;
    let state = Arc::new(State {
        db,
        inflight: Arc::new(Semaphore::new(cfg.max_inflight)),
        cfg,
    });
    let mut tasks = tokio::task::JoinSet::new();
    tokio::pin!(shutdown);
    loop {
        let stream = tokio::select! {
            () = &mut shutdown => break,
            r = listener.accept() => match r {
                Ok((s, _)) => s,
                // Out of descriptors, or a client that vanished: keep serving.
                Err(_) => {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    continue;
                }
            },
            Some(_) = tasks.join_next(), if !tasks.is_empty() => continue,
        };
        let Ok(permit) = Arc::clone(&conns).try_acquire_owned() else {
            drop(stream);
            continue;
        };
        let _ = stream.set_nodelay(true);
        let st = Arc::clone(&state);
        tasks.spawn(async move {
            let _permit = permit;
            let service = service_fn(move |req| {
                let st = Arc::clone(&st);
                async move { Ok::<_, Infallible>(api::handle(st, req).await) }
            });
            let _ = http1::Builder::new()
                .timer(TokioTimer::new())
                .header_read_timeout(header_timeout)
                .keep_alive(true)
                .serve_connection(TokioIo::new(stream), service)
                .await;
        });
    }
    // Let requests in progress finish, but not for long.
    let _ = tokio::time::timeout(Duration::from_secs(10), async {
        while tasks.join_next().await.is_some() {}
    })
    .await;
    Ok(())
}
