// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 WPWakanda LLC
//! QuantumFS - Quantum State Storage Layer for cr8OS
//!
//! A content-addressed chunk store for quantum state vectors. Every write goes
//! through [`io_uring_layer::IoLayer`], which submits ring entries where the
//! kernel allows it and falls back to the blocking pool where it does not.
//!
//! # What this layer does
//! - Serializes a [`QuantumState`] with bincode and optionally LZ4-block-compresses it
//! - Names each chunk by the BLAKE3 digest of the stored bytes
//! - Keeps a JSON metadata record per chunk beside the data, plus an in-process cache
//! - Reads many chunks concurrently through one batched submission
//!
//! # What this layer does not do
//! Replication, erasure coding and error correction are absent: a chunk lives on
//! this host only, and losing the directory loses the state. `aevov-mesh` integration
//! is a planned layer above this one, not a feature of it.

use io_uring_layer::{IoLayer, IoUringConfig};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{self, Result};
use std::path::{Path, PathBuf};

/// Quantum state chunk metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkMetadata {
    /// Unique chunk identifier (BLAKE3 hash)
    pub chunk_id: [u8; 32],
    /// Size in bytes
    pub size: u64,
    /// Number of qubits represented
    pub qubit_count: u32,
    /// Compression algorithm used
    pub compression: CompressionType,
    /// Creation timestamp (Unix epoch)
    pub created_at: u64,
}

/// Compression algorithms for quantum state storage
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum CompressionType {
    None,
    LZ4,
}

/// The largest state this layer allocates or accepts: 2^20 complex amplitudes is
/// about 16 MiB. `acl_interpreter::MAX_QUBITS` carries the same bound for the
/// grammar, and a test in nara-engine keeps the two from drifting.
pub const MAX_QUBITS: u32 = 20;

/// Quantum state representation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantumState {
    /// Number of qubits
    pub qubit_count: u32,
    /// State vector (complex amplitudes as pairs of f64)
    /// For n qubits, this has 2^n entries, each with (real, imag)
    pub amplitudes: Vec<(f64, f64)>,
    /// Measurement outcomes (if collapsed)
    pub measurements: Option<Vec<u8>>,
    /// Entanglement map (qubit -> entangled qubits)
    pub entanglement: HashMap<u32, Vec<u32>>,
}

impl QuantumState {
    /// Create a new quantum state initialized to |0...0⟩
    pub fn try_new(qubit_count: u32) -> Result<Self> {
        if qubit_count > MAX_QUBITS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{qubit_count} qubits exceeds the {MAX_QUBITS} limit"),
            ));
        }
        let state_size = 1usize << qubit_count;
        let mut amplitudes = vec![(0.0, 0.0); state_size];
        amplitudes[0] = (1.0, 0.0); // |0...0⟩

        Ok(Self {
            qubit_count,
            amplitudes,
            measurements: None,
            entanglement: HashMap::new(),
        })
    }

    /// Serialize state to bytes with compression
    pub fn to_bytes(&self, compression: CompressionType) -> Result<Vec<u8>> {
        let raw =
            bincode::serialize(self).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        match compression {
            CompressionType::None => Ok(raw),
            CompressionType::LZ4 => {
                lz4::block::compress(&raw, None, true).map_err(io::Error::other)
            }
        }
    }

    /// Deserialize state from bytes, rejecting a record whose amplitude count does
    /// not match its declared qubit width.
    pub fn from_bytes(data: &[u8], compression: CompressionType) -> Result<Self> {
        let raw = match compression {
            CompressionType::None => data.to_vec(),
            CompressionType::LZ4 => lz4::block::decompress(data, None)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?,
        };

        let state: Self = bincode::deserialize(&raw)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if state.qubit_count > MAX_QUBITS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "chunk declares {} qubits, above the {MAX_QUBITS} limit",
                    state.qubit_count
                ),
            ));
        }
        let expected = 1usize << state.qubit_count;
        if state.amplitudes.len() != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "chunk declares {} qubits, which is {expected} amplitudes, and carries {}",
                    state.qubit_count,
                    state.amplitudes.len()
                ),
            ));
        }
        Ok(state)
    }
}

/// QuantumFS storage layer
pub struct QuantumFS {
    /// Base storage directory
    storage_path: PathBuf,
    /// I/O layer (uses io_uring when available)
    io_layer: IoLayer,
    /// Chunk metadata cache
    chunk_cache: HashMap<[u8; 32], ChunkMetadata>,
    /// Default compression
    default_compression: CompressionType,
}

impl QuantumFS {
    /// Create a new QuantumFS instance
    pub fn new<P: AsRef<Path>>(storage_path: P) -> Result<Self> {
        let storage_path = storage_path.as_ref().to_path_buf();

        // Ensure storage directory exists
        std::fs::create_dir_all(&storage_path)?;
        std::fs::create_dir_all(storage_path.join("chunks"))?;
        std::fs::create_dir_all(storage_path.join("metadata"))?;

        Ok(Self {
            storage_path,
            io_layer: IoLayer::with_config(IoUringConfig {
                batch_concurrency: 32,
            }),
            chunk_cache: HashMap::new(),
            default_compression: CompressionType::LZ4,
        })
    }

    /// Store a quantum state and return its chunk ID
    pub async fn store_state(&mut self, state: &QuantumState) -> Result<[u8; 32]> {
        // Serialize with compression
        let data = state.to_bytes(self.default_compression)?;

        // Calculate chunk ID (BLAKE3 hash)
        let hash = blake3::hash(&data);
        let chunk_id: [u8; 32] = *hash.as_bytes();

        // Create metadata
        let metadata = ChunkMetadata {
            chunk_id,
            size: data.len() as u64,
            qubit_count: state.qubit_count,
            compression: self.default_compression,
            created_at: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_secs(),
        };

        // Store chunk data
        let chunk_path = self.chunk_path(&chunk_id);
        self.io_layer.write_file(&chunk_path, &data).await?;

        // Store metadata
        let meta_path = self.metadata_path(&chunk_id);
        let meta_bytes = serde_json::to_vec(&metadata)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        self.io_layer.write_file(&meta_path, &meta_bytes).await?;

        // Update cache
        self.chunk_cache.insert(chunk_id, metadata);

        log::debug!(
            "[QuantumFS] stored {} qubits, {} bytes, compression {:?}, id={:x?}",
            state.qubit_count,
            data.len(),
            self.default_compression,
            &chunk_id[..8]
        );

        Ok(chunk_id)
    }

    /// Retrieve a quantum state by chunk ID
    pub async fn retrieve_state(&self, chunk_id: &[u8; 32]) -> Result<QuantumState> {
        // Get metadata (from cache or disk)
        let metadata = self.get_metadata(chunk_id).await?;

        // Read chunk data
        let chunk_path = self.chunk_path(chunk_id);
        let data = self.io_layer.read_file(&chunk_path).await?;

        // Deserialize
        let state = QuantumState::from_bytes(&data, metadata.compression)?;

        log::debug!(
            "[QuantumFS] retrieved {} qubits, id={:x?}",
            state.qubit_count,
            &chunk_id[..8]
        );

        Ok(state)
    }

    /// Batch retrieve multiple quantum states.
    ///
    /// The batch path issues no metadata reads, so it decodes with
    /// `default_compression` rather than the recorded one. Chunks written at a
    /// different setting must go through [`QuantumFS::retrieve_state`].
    pub async fn retrieve_states_batch(&self, chunk_ids: &[[u8; 32]]) -> Vec<Result<QuantumState>> {
        let paths: Vec<PathBuf> = chunk_ids.iter().map(|id| self.chunk_path(id)).collect();

        let data_results = self.io_layer.read_files_batch(&paths).await;

        let mut results = Vec::with_capacity(chunk_ids.len());

        for (i, data_result) in data_results.into_iter().enumerate() {
            match data_result {
                Ok(data) => {
                    // Try to get compression type from cache
                    let compression = self
                        .chunk_cache
                        .get(&chunk_ids[i])
                        .map(|m| m.compression)
                        .unwrap_or(self.default_compression);

                    results.push(QuantumState::from_bytes(&data, compression));
                }
                Err(e) => results.push(Err(e)),
            }
        }

        results
    }

    /// Get chunk metadata
    async fn get_metadata(&self, chunk_id: &[u8; 32]) -> Result<ChunkMetadata> {
        // Check cache first
        if let Some(meta) = self.chunk_cache.get(chunk_id) {
            return Ok(meta.clone());
        }

        // Load from disk
        let meta_path = self.metadata_path(chunk_id);
        let data = self.io_layer.read_file(&meta_path).await?;

        serde_json::from_slice(&data).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// List all stored chunks
    pub fn list_chunks(&self) -> Result<Vec<[u8; 32]>> {
        let chunks_dir = self.storage_path.join("chunks");
        let mut chunk_ids = Vec::new();

        for entry in std::fs::read_dir(chunks_dir)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().to_string();

            if name.len() == 64 {
                if let Ok(bytes) = hex::decode(&name) {
                    if bytes.len() == 32 {
                        let mut id = [0u8; 32];
                        id.copy_from_slice(&bytes);
                        chunk_ids.push(id);
                    }
                }
            }
        }

        Ok(chunk_ids)
    }

    /// Delete a quantum state
    pub async fn delete_state(&mut self, chunk_id: &[u8; 32]) -> Result<()> {
        let chunk_path = self.chunk_path(chunk_id);
        let meta_path = self.metadata_path(chunk_id);

        tokio::fs::remove_file(&chunk_path).await?;
        tokio::fs::remove_file(&meta_path).await?;

        self.chunk_cache.remove(chunk_id);

        Ok(())
    }

    /// Get storage statistics
    pub fn stats(&self) -> QuantumFSStats {
        let chunks_dir = self.storage_path.join("chunks");
        let mut total_size = 0u64;
        let mut chunk_count = 0u64;
        let mut total_qubits = 0u64;

        if let Ok(entries) = std::fs::read_dir(chunks_dir) {
            for entry in entries.flatten() {
                if let Ok(meta) = entry.metadata() {
                    total_size += meta.len();
                    chunk_count += 1;
                }
            }
        }

        for meta in self.chunk_cache.values() {
            total_qubits += meta.qubit_count as u64;
        }

        QuantumFSStats {
            total_size_bytes: total_size,
            chunk_count,
            total_qubits,
            io_uring_enabled: self.io_layer.io_uring_available,
        }
    }

    fn chunk_path(&self, chunk_id: &[u8; 32]) -> PathBuf {
        self.storage_path.join("chunks").join(hex::encode(chunk_id))
    }

    fn metadata_path(&self, chunk_id: &[u8; 32]) -> PathBuf {
        self.storage_path
            .join("metadata")
            .join(format!("{}.json", hex::encode(chunk_id)))
    }
}

/// Storage statistics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantumFSStats {
    pub total_size_bytes: u64,
    pub chunk_count: u64,
    pub total_qubits: u64,
    pub io_uring_enabled: bool,
}

/// FFI handle management for callers written in C: allocate a store at a path,
/// release it. Reads and writes stay on the Rust side of this boundary.
#[cfg(feature = "ffi")]
pub mod ffi {
    use super::*;
    use std::ffi::{c_char, c_void, CStr};
    use std::ptr;

    /// Initialize a store rooted at `path` and hand back its handle.
    ///
    /// # Safety
    /// `path` must be null or point to a NUL-terminated string that stays
    /// readable for the duration of the call. A null path, a dangling pointer and
    /// a path that is not valid UTF-8 all yield a null handle, never a panic.
    #[no_mangle]
    pub unsafe extern "C" fn quantumfs_init(path: *const c_char) -> *mut c_void {
        if path.is_null() {
            return ptr::null_mut();
        }

        let path_str = match CStr::from_ptr(path).to_str() {
            Ok(s) => s,
            Err(_) => return ptr::null_mut(),
        };

        match QuantumFS::new(path_str) {
            Ok(qfs) => Box::into_raw(Box::new(qfs)) as *mut c_void,
            Err(_) => ptr::null_mut(),
        }
    }

    /// Release a handle from [`quantumfs_init`].
    ///
    /// # Safety
    /// `qfs` must be null or a handle this function returned that has not been
    /// freed and is not in use on another thread.
    #[no_mangle]
    pub unsafe extern "C" fn quantumfs_free(qfs: *mut c_void) {
        if !qfs.is_null() {
            let _ = Box::from_raw(qfs as *mut QuantumFS);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "quantumfs-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A Bell state: amplitudes on |00> and |11>, with the pair recorded as entangled.
    fn bell_state() -> QuantumState {
        let mut state = QuantumState::try_new(2).unwrap();
        state.amplitudes[0] = (0.707, 0.0);
        state.amplitudes[3] = (0.707, 0.0);
        state.entanglement.insert(0, vec![1]);
        state.entanglement.insert(1, vec![0]);
        state
    }

    #[test]
    fn a_state_beyond_the_bound_is_never_allocated() {
        assert!(QuantumState::try_new(MAX_QUBITS).is_ok());
        let err = QuantumState::try_new(MAX_QUBITS + 1).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("exceeds"), "read: {err}");
    }

    #[test]
    fn a_record_whose_amplitudes_disagree_with_its_width_is_refused() {
        let broken = QuantumState {
            qubit_count: 3,
            amplitudes: vec![(1.0, 0.0)],
            measurements: None,
            entanglement: HashMap::new(),
        };
        let bytes = broken.to_bytes(CompressionType::None).unwrap();
        let err = QuantumState::from_bytes(&bytes, CompressionType::None).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(
            err.to_string().contains("8 amplitudes"),
            "the message names the width it expected: {err}"
        );

        let oversized = QuantumState {
            qubit_count: MAX_QUBITS + 5,
            amplitudes: Vec::new(),
            measurements: None,
            entanglement: HashMap::new(),
        };
        let bytes = oversized.to_bytes(CompressionType::None).unwrap();
        assert!(QuantumState::from_bytes(&bytes, CompressionType::None).is_err());
    }

    #[tokio::test]
    async fn a_stored_state_round_trips_through_lz4() {
        let dir = scratch_dir("roundtrip");
        let mut qfs = QuantumFS::new(&dir).unwrap();
        let state = bell_state();
        let chunk_id = qfs.store_state(&state).await.unwrap();
        let retrieved = qfs.retrieve_state(&chunk_id).await.unwrap();
        assert_eq!(retrieved.qubit_count, 2);
        assert_eq!(
            retrieved.amplitudes, state.amplitudes,
            "every amplitude survives the compression path"
        );
        assert_eq!(retrieved.entanglement, state.entanglement);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn the_chunk_id_is_the_blake3_digest_of_the_stored_bytes() {
        let dir = scratch_dir("digest");
        let mut qfs = QuantumFS::new(&dir).unwrap();
        let state = bell_state();
        let chunk_id = qfs.store_state(&state).await.unwrap();
        let on_disk = std::fs::read(qfs.chunk_path(&chunk_id)).unwrap();
        assert_eq!(chunk_id, *blake3::hash(&on_disk).as_bytes());
        assert!(
            on_disk.len() < state.to_bytes(CompressionType::None).unwrap().len(),
            "the default setting compresses: {} stored vs {} raw",
            on_disk.len(),
            state.to_bytes(CompressionType::None).unwrap().len()
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn an_absent_chunk_reports_and_a_batch_keeps_its_slot() {
        let dir = scratch_dir("absent");
        let mut qfs = QuantumFS::new(&dir).unwrap();
        let stored = qfs.store_state(&bell_state()).await.unwrap();
        let missing = [7u8; 32];
        assert!(qfs.retrieve_state(&missing).await.is_err());
        let rows = qfs.retrieve_states_batch(&[stored, missing, stored]).await;
        assert_eq!(rows.len(), 3, "one row per requested id");
        assert!(rows[0].is_ok());
        assert!(rows[1].is_err(), "the absent id is reported, not dropped");
        assert_eq!(
            rows[2].as_ref().unwrap().amplitudes,
            bell_state().amplitudes
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn list_and_stats_follow_the_files_on_disk() {
        let dir = scratch_dir("listing");
        let mut qfs = QuantumFS::new(&dir).unwrap();
        assert!(qfs.list_chunks().unwrap().is_empty());
        assert_eq!(qfs.stats().chunk_count, 0);

        let first = qfs.store_state(&bell_state()).await.unwrap();
        let mut second = bell_state();
        second.amplitudes[1] = (0.25, -0.25);
        let second = qfs.store_state(&second).await.unwrap();

        let mut listed = qfs.list_chunks().unwrap();
        listed.sort();
        let mut expected = vec![first, second];
        expected.sort();
        assert_eq!(listed, expected, "both chunks are listed");
        let stats = qfs.stats();
        assert_eq!(stats.chunk_count, 2);
        assert_eq!(
            stats.total_qubits, 4,
            "two 2-qubit states are counted from metadata"
        );
        assert!(stats.total_size_bytes > 0);

        qfs.delete_state(&first).await.unwrap();
        assert_eq!(qfs.list_chunks().unwrap(), vec![second]);
        assert!(
            qfs.delete_state(&first).await.is_err(),
            "a second delete reports"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn metadata_survives_a_fresh_instance() {
        let dir = scratch_dir("reopen");
        let chunk_id;
        {
            let mut qfs = QuantumFS::new(&dir).unwrap();
            chunk_id = qfs.store_state(&bell_state()).await.unwrap();
        }
        let reopened = QuantumFS::new(&dir).unwrap();
        assert!(reopened.chunk_cache.is_empty(), "the cache is per instance");
        let retrieved = reopened.retrieve_state(&chunk_id).await.unwrap();
        assert_eq!(retrieved.amplitudes, bell_state().amplitudes);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(feature = "ffi")]
    #[test]
    fn the_c_handle_is_allocated_and_released() {
        use std::ffi::CString;

        let dir = scratch_dir("ffi");
        let c_path = CString::new(dir.to_str().unwrap()).unwrap();
        let handle = unsafe { ffi::quantumfs_init(c_path.as_ptr()) };
        assert!(!handle.is_null(), "a writable path yields a handle");
        assert!(
            dir.join("chunks").is_dir() && dir.join("metadata").is_dir(),
            "the handle comes with the on-disk layout"
        );
        unsafe { ffi::quantumfs_free(handle) };

        assert!(
            unsafe { ffi::quantumfs_init(std::ptr::null()) }.is_null(),
            "a null pointer is refused"
        );
        let blocked_path = dir.join("blocker").join("store");
        std::fs::write(dir.join("blocker"), b"not a directory").unwrap();
        let blocked = CString::new(blocked_path.to_str().unwrap()).unwrap();
        assert!(
            unsafe { ffi::quantumfs_init(blocked.as_ptr()) }.is_null(),
            "a path that cannot hold the layout is refused"
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
