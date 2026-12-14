use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::DurerError;

pub const SPLIT_NAMES: [&str; 4] = ["train", "dev", "anchor", "test"];

/// Pure-Rust RFC 6234 SHA-256 returning lowercase 64-char hex.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64) * 8;
    let mut padded = data.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0_u32; 64];
        for (i, word) in w.iter_mut().enumerate().take(16) {
            let off = i * 4;
            *word =
                u32::from_be_bytes([chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = Vec::with_capacity(32);
    for word in h {
        out.extend_from_slice(&word.to_be_bytes());
    }
    hex::encode(out)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitManifest {
    pub anchor_size: usize,
    pub counts: BTreeMap<String, usize>,
    pub dev_size: usize,
    pub exclude_tail: usize,
    pub manifest_sha256: String,
    pub n_test_pool: usize,
    pub n_train_pool: usize,
    pub seed: u64,
    pub splits_ids: BTreeMap<String, Vec<String>>,
    pub splits_indices: BTreeMap<String, Vec<usize>>,
    pub task: String,
}

#[derive(Debug, Serialize)]
struct SplitHashPayload<'a> {
    anchor_size: usize,
    dev_size: usize,
    exclude_tail: usize,
    n_test_pool: usize,
    n_train_pool: usize,
    seed: u64,
    splits_ids: &'a BTreeMap<String, Vec<String>>,
    task: &'a str,
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Verify every pair of splits has strictly disjoint canonical IDs.
pub fn assert_no_split_leakage(
    splits_ids: &BTreeMap<String, Vec<String>>,
) -> Result<(), DurerError> {
    let mut seen: HashMap<&str, &str> = HashMap::new();
    for split_name in SPLIT_NAMES {
        if let Some(ids) = splits_ids.get(split_name) {
            for item_id in ids {
                if let Some(prev) = seen.insert(item_id.as_str(), split_name) {
                    return Err(DurerError::InvalidInput(format!(
                        "split leakage detected: '{item_id}' present in both '{prev}' and '{split_name}'"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Partition `n_train` examples deterministically into disjoint `anchor`, `dev`, `train` and isolate `test`.
pub fn build_split_manifest(
    task_name: &str,
    n_train: usize,
    n_test: usize,
    seed: u64,
    dev_size: usize,
    anchor_size: usize,
    exclude_tail: usize,
) -> Result<SplitManifest, DurerError> {
    if exclude_tail > n_test {
        return Err(DurerError::InvalidInput(format!(
            "exclude_tail={exclude_tail} out of bounds for test size {n_test}"
        )));
    }
    if n_train <= dev_size + anchor_size {
        return Err(DurerError::InvalidInput(format!(
            "train pool size ({n_train}) must exceed dev_size ({dev_size}) + anchor_size ({anchor_size})"
        )));
    }

    let mut shuffled: Vec<usize> = (0..n_train).collect();
    let mut rng_state = seed;
    for i in (1..shuffled.len()).rev() {
        let j = (splitmix64(&mut rng_state) % ((i + 1) as u64)) as usize;
        shuffled.swap(i, j);
    }

    let mut anchor_indices = shuffled[..anchor_size].to_vec();
    let mut dev_indices = shuffled[anchor_size..anchor_size + dev_size].to_vec();
    let mut train_indices = shuffled[anchor_size + dev_size..].to_vec();
    anchor_indices.sort_unstable();
    dev_indices.sort_unstable();
    train_indices.sort_unstable();
    let test_indices: Vec<usize> = (0..(n_test - exclude_tail)).collect();

    let mut splits_indices = BTreeMap::new();
    splits_indices.insert("anchor".to_string(), anchor_indices.clone());
    splits_indices.insert("dev".to_string(), dev_indices.clone());
    splits_indices.insert("test".to_string(), test_indices.clone());
    splits_indices.insert("train".to_string(), train_indices.clone());

    let mut splits_ids = BTreeMap::new();
    splits_ids.insert(
        "anchor".to_string(),
        anchor_indices
            .iter()
            .map(|i| format!("train:{i}"))
            .collect(),
    );
    splits_ids.insert(
        "dev".to_string(),
        dev_indices.iter().map(|i| format!("train:{i}")).collect(),
    );
    splits_ids.insert(
        "test".to_string(),
        test_indices.iter().map(|i| format!("test:{i}")).collect(),
    );
    splits_ids.insert(
        "train".to_string(),
        train_indices.iter().map(|i| format!("train:{i}")).collect(),
    );

    assert_no_split_leakage(&splits_ids)?;

    let hash_payload = SplitHashPayload {
        anchor_size,
        dev_size,
        exclude_tail,
        n_test_pool: n_test,
        n_train_pool: n_train,
        seed,
        splits_ids: &splits_ids,
        task: task_name,
    };
    let encoded = serde_json::to_vec(&hash_payload)?;
    let manifest_sha256 = sha256_hex(&encoded);

    let counts = splits_ids
        .iter()
        .map(|(k, v)| (k.clone(), v.len()))
        .collect();

    Ok(SplitManifest {
        anchor_size,
        counts,
        dev_size,
        exclude_tail,
        manifest_sha256,
        n_test_pool: n_test,
        n_train_pool: n_train,
        seed,
        splits_ids,
        splits_indices,
        task: task_name.to_string(),
    })
}

/// Write canonical split manifest JSON to disk.
pub fn write_split_manifest(manifest: &SplitManifest, path: &Path) -> Result<(), DurerError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut body = serde_json::to_string_pretty(manifest)?;
    body.push('\n');
    fs::write(path, body.as_bytes())?;
    Ok(())
}

/// Load and validate a split manifest JSON from disk, rejecting split leakage.
pub fn load_split_manifest(path: &Path) -> Result<SplitManifest, DurerError> {
    if !path.is_file() {
        return Err(DurerError::NotFound(format!(
            "split manifest not found: {}",
            path.display()
        )));
    }
    let manifest: SplitManifest = serde_json::from_slice(&fs::read(path)?)?;
    assert_no_split_leakage(&manifest.splits_ids)?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn sha256_matches_nist_test_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn split_manifest_is_deterministic_and_leak_free() {
        let m1 = build_split_manifest("text2sql", 1000, 200, 7, 100, 32, 10).unwrap();
        let m2 = build_split_manifest("text2sql", 1000, 200, 7, 100, 32, 10).unwrap();
        assert_eq!(m1, m2);
        assert_eq!(m1.counts["anchor"], 32);
        assert_eq!(m1.counts["dev"], 100);
        assert_eq!(m1.counts["train"], 868);
        assert_eq!(m1.counts["test"], 190);

        let dir = tempdir().unwrap();
        let path = dir.path().join("split_manifest.json");
        write_split_manifest(&m1, &path).unwrap();
        let loaded = load_split_manifest(&path).unwrap();
        assert_eq!(loaded, m1);

        let mut leaky = m1.splits_ids.clone();
        let leaked_id = leaky["anchor"][0].clone();
        leaky.get_mut("test").unwrap().push(leaked_id);
        assert!(assert_no_split_leakage(&leaky).is_err());
    }
}
