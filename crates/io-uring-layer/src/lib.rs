// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! Async file I/O behind one API, with two submission paths.
//!
//! The `io_uring` feature puts a `tokio_uring` driver on its own thread and reads
//! and writes through submitted ring entries. Without that feature — and with it,
//! when the kernel refuses a ring — the same calls run on `std::fs` inside
//! `tokio`'s blocking pool. `io_uring_available` reports which path this layer
//! actually acquired, so a caller can tell acceleration from fallback instead of
//! reading the build configuration.

use std::io;
use std::path::{Path, PathBuf};

#[cfg(feature = "io_uring")]
use ring::Driver;

#[derive(Debug, Clone)]
pub struct IoUringConfig {
    /// Upper bound on files read concurrently by [`IoLayer::read_files_batch`].
    pub batch_concurrency: usize,
}

impl Default for IoUringConfig {
    fn default() -> Self {
        Self {
            batch_concurrency: 16,
        }
    }
}

pub struct IoLayer {
    config: IoUringConfig,
    /// True only while ring entries are being submitted on this layer's driver thread.
    pub io_uring_available: bool,
    /// The driver thread, present only under the `io_uring` feature. `None` when
    /// the kernel refused a ring, which is why the calls check it at each use.
    #[cfg(feature = "io_uring")]
    driver: Option<Driver>,
}

impl Default for IoLayer {
    fn default() -> Self {
        Self::new()
    }
}

impl IoLayer {
    pub fn new() -> Self {
        Self::with_config(IoUringConfig::default())
    }

    pub fn with_config(config: IoUringConfig) -> Self {
        let config = IoUringConfig {
            batch_concurrency: config.batch_concurrency.max(1),
        };
        #[cfg(feature = "io_uring")]
        if let Some(driver) = Driver::start() {
            return Self {
                config,
                io_uring_available: true,
                driver: Some(driver),
            };
        }
        Self {
            config,
            io_uring_available: false,
            #[cfg(feature = "io_uring")]
            driver: None,
        }
    }

    pub fn config(&self) -> &IoUringConfig {
        &self.config
    }

    pub async fn write_file(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        #[cfg(feature = "io_uring")]
        if let Some(driver) = &self.driver {
            return driver.write(path.to_path_buf(), data.to_vec()).await;
        }
        let path = path.to_path_buf();
        let bytes = data.to_vec();
        blocking(move || std::fs::write(&path, &bytes)).await
    }

    pub async fn read_file(&self, path: &Path) -> io::Result<Vec<u8>> {
        #[cfg(feature = "io_uring")]
        if let Some(driver) = &self.driver {
            return driver.read(path.to_path_buf()).await;
        }
        let path = path.to_path_buf();
        blocking(move || std::fs::read(&path)).await
    }

    /// Reads every path with at most `batch_concurrency` submissions in flight.
    /// The result is positionally aligned with `paths`: a missing file is an `Err`
    /// entry, never a dropped one.
    pub async fn read_files_batch(&self, paths: &[PathBuf]) -> Vec<io::Result<Vec<u8>>> {
        if paths.is_empty() {
            return Vec::new();
        }
        let limit = self.config.batch_concurrency;
        #[cfg(feature = "io_uring")]
        if let Some(driver) = &self.driver {
            return driver.read_batch(paths.to_vec(), limit).await;
        }
        let mut results = Vec::with_capacity(paths.len());
        for group in paths.chunks(limit) {
            let handles: Vec<_> = group
                .iter()
                .map(|path| {
                    let path = path.clone();
                    tokio::task::spawn_blocking(move || std::fs::read(&path))
                })
                .collect();
            for handle in handles {
                results.push(handle.await.unwrap_or_else(|join| Err(lost_worker(&join))));
            }
        }
        results
    }
}

async fn blocking<T, F>(work: F) -> io::Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> io::Result<T> + Send + 'static,
{
    match tokio::task::spawn_blocking(work).await {
        Ok(inner) => inner,
        Err(join) => Err(lost_worker(&join)),
    }
}

fn lost_worker(join: &tokio::task::JoinError) -> io::Error {
    io::Error::other(format!("blocking I/O worker did not finish: {join}"))
}

#[cfg(feature = "io_uring")]
mod ring {
    use super::*;
    use futures::stream::{iter as stream_iter, StreamExt};
    use std::sync::mpsc;
    use std::time::Duration;
    use tokio::sync::{mpsc as async_mpsc, oneshot};

    enum Job {
        Read {
            path: PathBuf,
            reply: oneshot::Sender<io::Result<Vec<u8>>>,
        },
        Write {
            path: PathBuf,
            bytes: Vec<u8>,
            reply: oneshot::Sender<io::Result<()>>,
        },
        ReadBatch {
            paths: Vec<PathBuf>,
            limit: usize,
            reply: oneshot::Sender<Vec<io::Result<Vec<u8>>>>,
        },
    }

    pub struct Driver {
        jobs: async_mpsc::UnboundedSender<Job>,
    }

    impl Driver {
        pub(super) fn start() -> Option<Driver> {
            let (jobs, mut inbox) = async_mpsc::unbounded_channel::<Job>();
            let (ready, handshake) = mpsc::sync_channel::<()>(1);
            let thread = std::thread::Builder::new()
                .name("io-uring-layer".to_string())
                .spawn(move || {
                    let body = std::panic::AssertUnwindSafe(move || {
                        tokio_uring::start(async move {
                            // Reaching this line means a ring was created; a kernel
                            // that refuses io_uring panics inside start() instead.
                            let _ = ready.send(());
                            while let Some(job) = inbox.recv().await {
                                serve(job).await;
                            }
                        })
                    });
                    let _ = std::panic::catch_unwind(body);
                })
                .ok()?;
            let driver = Driver { jobs };
            match handshake.recv_timeout(Duration::from_secs(5)) {
                Ok(()) => {
                    std::mem::forget(thread);
                    Some(driver)
                }
                Err(_) => {
                    drop(driver);
                    let _ = thread.join();
                    None
                }
            }
        }

        pub(super) async fn read(&self, path: PathBuf) -> io::Result<Vec<u8>> {
            let (reply, wait) = oneshot::channel();
            self.jobs
                .send(Job::Read { path, reply })
                .map_err(|_| driver_gone())?;
            wait.await.map_err(|_| driver_gone())?
        }

        pub(super) async fn write(&self, path: PathBuf, bytes: Vec<u8>) -> io::Result<()> {
            let (reply, wait) = oneshot::channel();
            self.jobs
                .send(Job::Write { path, bytes, reply })
                .map_err(|_| driver_gone())?;
            wait.await.map_err(|_| driver_gone())?
        }

        pub(super) async fn read_batch(
            &self,
            paths: Vec<PathBuf>,
            limit: usize,
        ) -> Vec<io::Result<Vec<u8>>> {
            let (reply, wait) = oneshot::channel();
            let count = paths.len();
            if self
                .jobs
                .send(Job::ReadBatch {
                    paths,
                    limit,
                    reply,
                })
                .is_err()
            {
                return (0..count).map(|_| Err(driver_gone())).collect();
            }
            match wait.await {
                Ok(rows) => rows,
                Err(_) => (0..count).map(|_| Err(driver_gone())).collect(),
            }
        }
    }

    async fn serve(job: Job) {
        match job {
            Job::Read { path, reply } => {
                let _ = reply.send(read_one(path).await);
            }
            Job::Write { path, bytes, reply } => {
                let _ = reply.send(write_one(path, bytes).await);
            }
            Job::ReadBatch {
                paths,
                limit,
                reply,
            } => {
                let rows = stream_iter(paths.into_iter().map(read_one))
                    .buffered(limit.max(1))
                    .collect::<Vec<_>>()
                    .await;
                let _ = reply.send(rows);
            }
        }
    }

    async fn read_one(path: PathBuf) -> io::Result<Vec<u8>> {
        let len = std::fs::metadata(&path)?.len() as usize;
        let file = tokio_uring::fs::File::open(&path).await?;
        let (result, buf) = file.read_exact_at(vec![0u8; len], 0).await;
        result?;
        Ok(buf)
    }

    async fn write_one(path: PathBuf, bytes: Vec<u8>) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = tokio_uring::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)
            .await?;
        let (result, _) = file.write_all_at(bytes, 0).await;
        result
    }

    fn driver_gone() -> io::Error {
        io::Error::new(io::ErrorKind::BrokenPipe, "io_uring driver is not running")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "io-uring-layer-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn round_trips_on_whichever_path_is_available() {
        let dir = scratch_dir("roundtrip");
        let layer = IoLayer::new();
        let file = dir.join("chunk");
        layer.write_file(&file, b"resonance").await.unwrap();
        assert_eq!(layer.read_file(&file).await.unwrap(), b"resonance");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn a_missing_file_keeps_its_slot_in_a_batch() {
        let dir = scratch_dir("batch");
        let layer = IoLayer::with_config(IoUringConfig {
            batch_concurrency: 2,
        });
        let present = dir.join("present");
        layer.write_file(&present, b"seed").await.unwrap();
        let rows = layer
            .read_files_batch(&[present.clone(), dir.join("absent"), present.clone()])
            .await;
        assert_eq!(rows.len(), 3, "one row per requested path");
        assert_eq!(rows[0].as_ref().unwrap(), b"seed");
        assert!(
            rows[1].is_err(),
            "the absent path reports, it is not skipped"
        );
        assert_eq!(rows[2].as_ref().unwrap(), b"seed");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn an_empty_batch_reads_nothing() {
        let layer = IoLayer::new();
        assert!(layer.read_files_batch(&[]).await.is_empty());
    }

    #[tokio::test]
    async fn a_zero_length_file_round_trips() {
        let dir = scratch_dir("empty-file");
        let layer = IoLayer::new();
        let file = dir.join("zero");
        layer.write_file(&file, b"").await.unwrap();
        assert_eq!(layer.read_file(&file).await.unwrap(), Vec::new());
        assert_eq!(
            layer.read_files_batch(&[file]).await[0].as_ref().unwrap(),
            &Vec::new()
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// With the `io_uring` feature compiled in, this reports whether a ring was
    /// actually acquired and exercises the submission path. A kernel or seccomp
    /// policy that refuses `io_uring_setup` is supported, so the row prints a
    /// skip line rather than failing; CI surfaces that line in its summary.
    #[cfg(feature = "io_uring")]
    #[tokio::test]
    async fn the_ring_submission_path_round_trips_when_the_kernel_grants_a_ring() {
        let dir = scratch_dir("ring");
        let layer = IoLayer::new();
        if !layer.io_uring_available {
            eprintln!("SKIP ring-path row: the kernel refused an io_uring ring here");
            return;
        }
        eprintln!("ring-path row: a ring was acquired, the submission path ran");
        let file = dir.join("submitted");
        let payload: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
        layer.write_file(&file, &payload).await.unwrap();
        assert_eq!(layer.read_file(&file).await.unwrap(), payload);
        let many: Vec<PathBuf> = (0..12).map(|i| dir.join(format!("chunk-{i}"))).collect();
        for path in &many {
            layer.write_file(path, b"mesh").await.unwrap();
        }
        let rows = IoLayer::with_config(IoUringConfig {
            batch_concurrency: 4,
        })
        .read_files_batch(&many)
        .await;
        assert_eq!(rows.len(), many.len());
        assert!(
            rows.iter()
                .all(|r| r.as_ref().map(|b| b == b"mesh").unwrap_or(false)),
            "batch results must stay aligned with the requested paths"
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
