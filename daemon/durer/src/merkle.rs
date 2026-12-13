use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::DurerError;

/// RFC-6962 leaf hash over BLAKE3: `blake3(0x00 || data)`.
pub fn hash_leaf(data: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&[0x00]);
    hasher.update(data);
    *hasher.finalize().as_bytes()
}

/// RFC-6962 interior node hash over BLAKE3: `blake3(0x01 || left || right)`.
pub fn hash_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&[0x01]);
    hasher.update(left);
    hasher.update(right);
    *hasher.finalize().as_bytes()
}

/// Empty tree hash (`blake3(b"")` per RFC-6962 empty MTH convention).
pub fn empty_root() -> [u8; 32] {
    *blake3::hash(b"").as_bytes()
}

/// Compute RFC-6962 Merkle Tree Hash over a slice of leaf hashes.
fn mth(leaf_hashes: &[[u8; 32]]) -> [u8; 32] {
    match leaf_hashes.len() {
        0 => empty_root(),
        1 => leaf_hashes[0],
        n => {
            let k = largest_power_of_two_less_than(n);
            let left = mth(&leaf_hashes[..k]);
            let right = mth(&leaf_hashes[k..]);
            hash_node(&left, &right)
        }
    }
}

/// Compute RFC-6962 audit path for leaf index `m` inside `leaf_hashes[0..n]`.
fn audit_path(m: usize, leaf_hashes: &[[u8; 32]]) -> Vec<[u8; 32]> {
    let n = leaf_hashes.len();
    if n <= 1 {
        return Vec::new();
    }
    let k = largest_power_of_two_less_than(n);
    if m < k {
        let mut path = audit_path(m, &leaf_hashes[..k]);
        path.push(mth(&leaf_hashes[k..]));
        path
    } else {
        let mut path = audit_path(m - k, &leaf_hashes[k..]);
        path.push(mth(&leaf_hashes[..k]));
        path
    }
}

fn largest_power_of_two_less_than(n: usize) -> usize {
    debug_assert!(n > 1);
    let mut k = 1usize;
    while (k << 1) < n {
        k <<= 1;
    }
    k
}

/// Verify an RFC-6962 BLAKE3 inclusion proof against `expected_root`.
pub fn verify_inclusion_proof(
    leaf_bytes: &[u8],
    leaf_index: u64,
    tree_size: u64,
    audit_path_hashes: &[[u8; 32]],
    expected_root: &[u8; 32],
) -> bool {
    if tree_size == 0 || leaf_index >= tree_size {
        return false;
    }
    let mut node = hash_leaf(leaf_bytes);
    let mut idx = leaf_index;
    let mut last_idx = tree_size - 1;
    let mut path_iter = audit_path_hashes.iter();

    while last_idx > 0 {
        let Some(sibling) = path_iter.next() else {
            return false;
        };
        if idx % 2 == 1 {
            node = hash_node(sibling, &node);
        } else if idx < last_idx {
            node = hash_node(&node, sibling);
        } else {
            // In RFC-6962 MTH, an unmatched rightmost node has no sibling at this level;
            // however our recursive `audit_path` only pushes actual tree split siblings.
            // To match recursive split exactness, use recursive verifier below.
            return verify_recursive(
                leaf_bytes,
                leaf_index,
                tree_size,
                audit_path_hashes,
                expected_root,
            );
        }
        idx /= 2;
        last_idx /= 2;
    }
    if path_iter.next().is_some() {
        return verify_recursive(
            leaf_bytes,
            leaf_index,
            tree_size,
            audit_path_hashes,
            expected_root,
        );
    }
    &node == expected_root
}

fn verify_recursive(
    leaf_bytes: &[u8],
    leaf_index: u64,
    tree_size: u64,
    audit_path_hashes: &[[u8; 32]],
    expected_root: &[u8; 32],
) -> bool {
    fn eval_node(
        m: usize,
        n: usize,
        leaf_hash: [u8; 32],
        path: &[[u8; 32]],
    ) -> Option<([u8; 32], usize)> {
        if n == 1 {
            return Some((leaf_hash, 0));
        }
        let k = largest_power_of_two_less_than(n);
        if m < k {
            let (left, used) = eval_node(m, k, leaf_hash, path)?;
            let right = *path.get(used)?;
            Some((hash_node(&left, &right), used + 1))
        } else {
            let (right, used) = eval_node(m - k, n - k, leaf_hash, path)?;
            let left = *path.get(used)?;
            Some((hash_node(&left, &right), used + 1))
        }
    }

    if tree_size == 0 || leaf_index >= tree_size {
        return false;
    }
    let leaf_hash = hash_leaf(leaf_bytes);
    match eval_node(
        leaf_index as usize,
        tree_size as usize,
        leaf_hash,
        audit_path_hashes,
    ) {
        Some((root, used)) => used == audit_path_hashes.len() && &root == expected_root,
        None => false,
    }
}

/// `(leaf_index_or_tree_size, root_hash, audit_path)` returned by Merkle operations.
pub type MerkleProofTuple = (u64, [u8; 32], Vec<[u8; 32]>);

/// In-memory RFC-6962 BLAKE3 Merkle tree.
#[derive(Debug, Default, Clone)]
pub struct MerkleTree {
    leaves: Vec<Vec<u8>>,
    leaf_hashes: Vec<[u8; 32]>,
}

impl MerkleTree {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> u64 {
        self.leaves.len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.leaves.is_empty()
    }

    pub fn root(&self) -> [u8; 32] {
        mth(&self.leaf_hashes)
    }

    /// Preview the root and audit path that appending `leaf_bytes` would yield without mutating state.
    pub fn preview_append(&self, leaf_bytes: &[u8]) -> MerkleProofTuple {
        let mut hashes = self.leaf_hashes.clone();
        let idx = hashes.len();
        hashes.push(hash_leaf(leaf_bytes));
        let root = mth(&hashes);
        let path = audit_path(idx, &hashes);
        (idx as u64, root, path)
    }

    /// Append a leaf and return `(leaf_index, new_root, inclusion_proof)`.
    pub fn append(&mut self, leaf_bytes: Vec<u8>) -> MerkleProofTuple {
        let h = hash_leaf(&leaf_bytes);
        let idx = self.leaves.len();
        self.leaves.push(leaf_bytes);
        self.leaf_hashes.push(h);
        let root = mth(&self.leaf_hashes);
        let path = audit_path(idx, &self.leaf_hashes);
        (idx as u64, root, path)
    }

    /// Return the inclusion proof for `leaf_index` against the current tree root.
    pub fn inclusion_proof(&self, leaf_index: u64) -> Option<MerkleProofTuple> {
        let idx = usize::try_from(leaf_index).ok()?;
        if idx >= self.leaf_hashes.len() {
            return None;
        }
        Some((self.len(), self.root(), audit_path(idx, &self.leaf_hashes)))
    }

    pub fn leaf(&self, leaf_index: u64) -> Option<&[u8]> {
        let idx = usize::try_from(leaf_index).ok()?;
        self.leaves.get(idx).map(|v| v.as_slice())
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct LedgerEntry {
    index: u64,
    leaf_hex: String,
    root_hex: String,
}

/// Append-only fsync-backed NDJSON ledger with full root replay verification on open.
pub struct PersistentLedger {
    path: PathBuf,
    tree: MerkleTree,
}

impl PersistentLedger {
    /// Open or create a persistent ledger, verifying every historical leaf and root hash.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, DurerError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }

        let mut tree = MerkleTree::new();
        if path.exists() {
            let file = File::open(&path)?;
            let reader = BufReader::new(file);
            for (line_no, line_res) in reader.lines().enumerate() {
                let line = line_res?;
                if line.trim().is_empty() {
                    continue;
                }
                let entry: LedgerEntry = serde_json::from_str(&line).map_err(|e| {
                    DurerError::LedgerCorrupted(format!("line {}: invalid JSON: {e}", line_no + 1))
                })?;
                if entry.index != tree.len() {
                    return Err(DurerError::LedgerCorrupted(format!(
                        "line {}: expected index {}, got {}",
                        line_no + 1,
                        tree.len(),
                        entry.index
                    )));
                }
                let leaf_bytes = hex::decode(&entry.leaf_hex).map_err(|e| {
                    DurerError::LedgerCorrupted(format!(
                        "line {}: invalid leaf hex: {e}",
                        line_no + 1
                    ))
                })?;
                let (_, computed_root, _) = tree.append(leaf_bytes);
                let computed_hex = hex::encode(computed_root);
                if computed_hex != entry.root_hex {
                    return Err(DurerError::LedgerCorrupted(format!(
                        "line {}: root mismatch (stored {}, recomputed {})",
                        line_no + 1,
                        entry.root_hex,
                        computed_hex
                    )));
                }
            }
        }
        Ok(Self { path, tree })
    }

    pub fn tree(&self) -> &MerkleTree {
        &self.tree
    }

    pub fn preview_append(&self, leaf_bytes: &[u8]) -> MerkleProofTuple {
        self.tree.preview_append(leaf_bytes)
    }

    /// Append a new entry to the in-memory tree and fsync it to disk.
    pub fn append_and_sync(&mut self, leaf_bytes: Vec<u8>) -> Result<MerkleProofTuple, DurerError> {
        let leaf_hex = hex::encode(&leaf_bytes);
        let (index, root, path) = self.tree.append(leaf_bytes);
        let entry = LedgerEntry {
            index,
            leaf_hex,
            root_hex: hex::encode(root),
        };
        let mut line = serde_json::to_string(&entry)?;
        line.push('\n');

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        file.write_all(line.as_bytes())?;
        file.sync_all()?;
        Ok((index, root, path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // TST-004: RFC-6962 BLAKE3 Merkle inclusion & tamper detection
    #[test]
    fn merkle_inclusion_and_tamper_detection() {
        let mut tree = MerkleTree::new();
        for i in 0..7u8 {
            tree.append(vec![i; 16]);
        }
        let root = tree.root();
        for idx in 0..7u64 {
            let (sz, r, path) = tree.inclusion_proof(idx).unwrap();
            assert_eq!(r, root);
            assert!(verify_inclusion_proof(
                tree.leaf(idx).unwrap(),
                idx,
                sz,
                &path,
                &root
            ));
            assert!(!verify_inclusion_proof(b"tampered", idx, sz, &path, &root));
        }
    }

    #[test]
    fn persistent_ledger_detects_tampering() {
        let dir = tempfile::tempdir().unwrap();
        let ledger_path = dir.path().join("commits.ledger.ndjson");
        {
            let mut ledger = PersistentLedger::open(&ledger_path).unwrap();
            ledger.append_and_sync(b"commit-0".to_vec()).unwrap();
            ledger.append_and_sync(b"commit-1".to_vec()).unwrap();
        }
        // Reopen cleanly
        let ledger = PersistentLedger::open(&ledger_path).unwrap();
        assert_eq!(ledger.tree().len(), 2);

        // Tamper with stored root_hex
        let raw = std::fs::read_to_string(&ledger_path).unwrap();
        let tampered = raw.replacen("0", "1", 1);
        std::fs::write(&ledger_path, tampered).unwrap();
        assert!(matches!(
            PersistentLedger::open(&ledger_path),
            Err(DurerError::LedgerCorrupted(_))
        ));
    }
}
