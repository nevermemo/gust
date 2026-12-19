//! The on-disk pipeline cache (D414, provisional): one wgpu `PipelineCache` per device, loaded from a file at open and
//! written only by [`HeadlessDevice::save_pipeline_cache`](crate::HeadlessDevice::save_pipeline_cache).
//!
//! File layout, all integers little endian: magic `GUSTPC01`, format version `u32`, blob length `u64`, index length
//! `u64`, checksum `u64` (FNV-1a 64 over 8-byte words, then the tail bytes) of the index bytes followed by the blob, the adapter's `driver` and `driver_info`
//! (each a `u32` length and UTF-8 bytes), the index (a `u32` count, then per entry the artifact key, the entry point
//! and a layout-variant byte), then wgpu's blob. The checksum guards against a damaged file, not against an edited one.

use std::collections::HashSet;
use std::path::PathBuf;

use crate::Error;

const MAGIC: &[u8; 8] = b"GUSTPC01";
const VERSION: u32 = 1;

/// What the opened device made of its pipeline cache file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum PipelineDiskCacheState {
    /// No directory was set ([`DeviceOptions::pipeline_cache_dir`](crate::DeviceOptions::pipeline_cache_dir) is
    /// `None`), or the device was adopted with `adopt`. The default.
    #[default]
    Off,
    /// A directory was set but the device cannot use it: no `PIPELINE_CACHE` feature, no cache key for the adapter
    /// (every backend but Vulkan has none), or `wasm32`. Nothing was read and a save writes nothing.
    Unsupported,
    /// The file did not exist; the cache starts empty.
    Empty,
    /// The file was valid for this adapter and driver and its blob was handed to wgpu.
    Loaded,
    /// The file was unreadable, corrupt, truncated or written for another driver. It was ignored and the cache starts
    /// empty; the next save replaces it.
    Rejected,
}

/// What the disk cache of a device did ([`HeadlessDevice::pipeline_disk_cache_stats`](crate::HeadlessDevice)).
///
/// `known` and `new` count GUST's own index of the file, not the driver: a driver does not report whether it used an
/// entry. `known` is the number of pipelines built whose identity (artifact key, entry point, layout variant) was in
/// the loaded index; `new` is every other pipeline built through the cache. Two threads that race to compile one kernel
/// both build it, so one miss of the in-process cache can count two builds here. Two threads that race to compile one kernel
/// both build it, so one miss of the in-process cache can count two builds here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct PipelineDiskCacheStats {
    /// What the open made of the file.
    pub state: PipelineDiskCacheState,
    /// The number of identities in the loaded index; 0 unless the state is `Loaded`.
    pub loaded_entries: usize,
    /// Pipelines built whose identity the loaded index held.
    pub known: u64,
    /// Pipelines built whose identity the loaded index did not hold.
    pub new: u64,
}

/// What [`HeadlessDevice::save_pipeline_cache`](crate::HeadlessDevice::save_pipeline_cache) wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PipelineCacheSave {
    /// The file written; `None` when nothing was (the cache is off or unsupported, the driver gave no data, or the
    /// file, as this device last loaded or wrote it, already held every identity the device knows).
    pub path: Option<PathBuf>,
    /// The size of the file in bytes; 0 when nothing was written.
    pub bytes: u64,
    /// The identities the file's index holds; when the file stayed because it was current, its count (as this device
    /// last loaded or wrote it); otherwise 0 when nothing was written.
    pub entries: usize,
}

/// A pipeline's identity in the index: the artifact key, the entry point and whether it is the filterable variant.
pub(crate) type Identity = (String, String, bool);

#[derive(Default)]
pub(crate) struct DiskCache {
    state: PipelineDiskCacheState,
    path: Option<PathBuf>,
    pub(crate) cache: Option<wgpu::PipelineCache>,
    driver: (String, String),
    loaded: HashSet<Identity>,
    built: HashSet<Identity>,
    /// How many identities the file held when this device last loaded or wrote it: the loaded index when the state
    /// was `Loaded`, then what the last save of this device wrote; `None` when no valid file is known or saves
    /// overlapped. The file is never read again, so a file another process changed or deleted since is not noticed.
    /// The index only grows, so the file is current, as far as this device knows, when the index has this many
    /// identities.
    on_disk: Option<usize>,
    /// Saves of this device that began and have not finished.
    saves_in_flight: usize,
    /// Whether two saves of this device were in flight at once since the last time none was.
    overlapped: bool,
    known: u64,
    new: u64,
}

const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a over little-endian 8-byte words, then the tail byte by byte, continuing from `hash`: a large blob is not
/// hashed a byte at a time. Each step is a bijection of the state, so a change in any one word changes the result.
fn fnv_words(mut hash: u64, bytes: &[u8]) -> u64 {
    let (words, tail) = bytes.as_chunks::<8>();
    for word in words {
        hash = (hash ^ u64::from_le_bytes(*word)).wrapping_mul(FNV_PRIME);
    }
    for &byte in tail {
        hash = (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME);
    }
    hash
}

/// The checksum of a file: the index bytes, then the blob.
fn checksum_of(index: &[u8], blob: &[u8]) -> u64 {
    fnv_words(fnv_words(0xcbf2_9ce4_8422_2325, index), blob)
}

// The reader and `parse` serve the open, which reads no file on `wasm32`.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
struct Reader<'a>(&'a [u8]);

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        (n <= self.0.len()).then(|| {
            let (head, tail) = self.0.split_at(n);
            self.0 = tail;
            head
        })
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn string(&mut self) -> Option<String> {
        let n = self.u32()? as usize;
        String::from_utf8(self.take(n)?.to_vec()).ok()
    }
}

fn put_string(out: &mut Vec<u8>, text: &str) {
    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

/// The file's bytes for `index` (sorted, so equal indexes give equal files) and wgpu's `blob`.
fn encode(driver: &(String, String), index: &HashSet<Identity>, blob: &[u8]) -> Vec<u8> {
    let mut entries: Vec<_> = index.iter().collect();
    entries.sort();
    let mut idx = (entries.len() as u32).to_le_bytes().to_vec();
    for (key, entry, filterable) in entries {
        put_string(&mut idx, key);
        put_string(&mut idx, entry);
        idx.push(u8::from(*filterable));
    }
    let mut out = Vec::with_capacity(128 + idx.len() + blob.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(blob.len() as u64).to_le_bytes());
    out.extend_from_slice(&(idx.len() as u64).to_le_bytes());
    out.extend_from_slice(&checksum_of(&idx, blob).to_le_bytes());
    put_string(&mut out, &driver.0);
    put_string(&mut out, &driver.1);
    out.extend_from_slice(&idx);
    out.extend_from_slice(blob);
    out
}

/// The index and the blob of a file written for `driver`, or `None` for anything else: a wrong magic, version or
/// driver, a length that does not add up, a checksum mismatch or an index that does not parse.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn parse<'a>(file: &'a [u8], driver: &(String, String)) -> Option<(HashSet<Identity>, &'a [u8])> {
    let mut reader = Reader(file);
    if reader.take(8)? != MAGIC || reader.u32()? != VERSION {
        return None;
    }
    let (blob_len, index_len, checksum) = (reader.u64()?, reader.u64()?, reader.u64()?);
    if reader.string()? != driver.0 || reader.string()? != driver.1 {
        return None;
    }
    let body = reader.0;
    if u64::try_from(body.len()).ok()? != index_len.checked_add(blob_len)? {
        return None;
    }
    let (index_bytes, blob) = body.split_at(usize::try_from(index_len).ok()?);
    if checksum_of(index_bytes, blob) != checksum {
        return None;
    }
    let mut index = Reader(index_bytes);
    let count = index.u32()? as usize;
    // Each entry is at least 9 bytes, so a count beyond that is not an index.
    if count > index_bytes.len() / 9 {
        return None;
    }
    let mut entries = HashSet::with_capacity(count);
    for _ in 0..count {
        let (key, entry) = (index.string()?, index.string()?);
        entries.insert((key, entry, *index.take(1)?.first()? != 0));
    }
    index.0.is_empty().then_some((entries, blob))
}

impl DiskCache {
    /// Open the cache of a device on `info` under `dir`: read the file once and create the wgpu cache.
    pub(crate) fn open(
        device: &wgpu::Device,
        info: &wgpu::AdapterInfo,
        dir: Option<&std::path::Path>,
    ) -> Self {
        let Some(dir) = dir else {
            return Self::default();
        };
        let unsupported = Self {
            state: PipelineDiskCacheState::Unsupported,
            ..Self::default()
        };
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (device, info, dir);
            unsupported
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let key = wgpu::util::pipeline_cache_key(info);
            let (true, Some(key)) = (
                device.features().contains(wgpu::Features::PIPELINE_CACHE),
                key,
            ) else {
                return unsupported;
            };
            let path = dir.join(format!("{key}.gustpc"));
            let driver = (info.driver.clone(), info.driver_info.clone());
            let read = std::fs::read(&path);
            let (state, parsed) = match &read {
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    (PipelineDiskCacheState::Empty, None)
                }
                Err(_) => (PipelineDiskCacheState::Rejected, None),
                Ok(file) => match parse(file, &driver) {
                    Some(parsed) => (PipelineDiskCacheState::Loaded, Some(parsed)),
                    None => (PipelineDiskCacheState::Rejected, None),
                },
            };
            let (loaded, blob) = parsed.unwrap_or_default();
            let on_disk = (state == PipelineDiskCacheState::Loaded).then_some(loaded.len());
            // SAFETY: `create_pipeline_cache` needs data that a `PipelineCache::get_data` call produced. `blob` is the
            // blob of a file that passed the header check (magic, format version, this adapter's `driver` and
            // `driver_info`) and the FNV-1a checksum over its index and blob, so it is the byte string GUST's own
            // `save_pipeline_cache` stored for this driver. The directory is trusted input: someone who can write the
            // file can also forge the header and the checksum. `fallback: true` makes wgpu drop a blob its own header
            // check refuses.
            let cache = unsafe {
                device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                    label: Some("GUST pipeline cache"),
                    data: (!blob.is_empty()).then_some(blob),
                    fallback: true,
                })
            };
            Self {
                state,
                path: Some(path),
                cache: Some(cache),
                driver,
                loaded,
                on_disk,
                ..Self::default()
            }
        }
    }

    /// Count a pipeline that was just built through the cache.
    pub(crate) fn note_built(&mut self, identity: Identity) {
        if self.loaded.contains(&identity) {
            self.known += 1;
        } else {
            self.new += 1;
        }
        self.built.insert(identity);
    }

    pub(crate) fn stats(&self) -> PipelineDiskCacheStats {
        PipelineDiskCacheStats {
            state: self.state,
            loaded_entries: self.loaded.len(),
            known: self.known,
            new: self.new,
        }
    }

    /// What a save needs, copied out so that the caller can release the lock before the driver is asked for its data;
    /// `None` when the cache is off or unsupported.
    ///
    /// Every `Some` must be matched by one [`finish_save`](Self::finish_save). A save that begins while another of
    /// this device is in flight forgets what is on disk: their renames may land in either order, so the next save
    /// after them writes.
    pub(crate) fn pending_save(&mut self) -> Option<PendingSave> {
        let (cache, path) = (self.cache.clone()?, self.path.clone()?);
        self.begin_save();
        Some(PendingSave {
            cache,
            path,
            unchanged: self.unchanged_entries(),
            index: self.loaded.union(&self.built).cloned().collect(),
            driver: self.driver.clone(),
        })
    }

    fn begin_save(&mut self) {
        if self.saves_in_flight > 0 {
            self.overlapped = true;
            self.on_disk = None;
        }
        self.saves_in_flight += 1;
    }

    /// The number of identities in the index: the loaded ones and the ones built since.
    fn index_len(&self) -> usize {
        self.loaded.union(&self.built).count()
    }

    /// The entry count of the file when it already holds an index as big as the current one, so that a save has
    /// nothing new to write; `None` when it must be written.
    fn unchanged_entries(&self) -> Option<usize> {
        self.on_disk.filter(|&on_disk| on_disk == self.index_len())
    }

    /// End a save from [`pending_save`](Self::pending_save): `wrote` is the entry count of the file it wrote, `None`
    /// when it wrote nothing or failed. The count is kept unless saves overlapped.
    pub(crate) fn finish_save(&mut self, wrote: Option<usize>) {
        self.saves_in_flight -= 1;
        if self.saves_in_flight > 0 {
            return;
        }
        if std::mem::take(&mut self.overlapped) {
            self.on_disk = None;
        } else if wrote.is_some() {
            self.on_disk = wrote;
        }
    }
}

/// A save in progress: the wgpu cache handle and the index as they were when the save began.
pub(crate) struct PendingSave {
    cache: wgpu::PipelineCache,
    path: PathBuf,
    index: HashSet<Identity>,
    driver: (String, String),
    /// `Some(n)` when the file already holds all `n` identities of `index`: the save writes nothing.
    unchanged: Option<usize>,
}

impl PendingSave {
    /// Ask the driver for its data and write the file; nothing is written when the file already holds every identity
    /// of the index (it reports that file's entry count and no path) or when the driver returns no data.
    pub(crate) fn write(self) -> Result<PipelineCacheSave, Error> {
        if let Some(entries) = self.unchanged {
            return Ok(PipelineCacheSave {
                path: None,
                bytes: 0,
                entries,
            });
        }
        match self.cache.get_data().filter(|blob| !blob.is_empty()) {
            Some(blob) => write_file(self.path, &blob, &self.index, &self.driver),
            None => Ok(PipelineCacheSave {
                path: None,
                bytes: 0,
                entries: 0,
            }),
        }
    }
}

/// How old a leftover `<key>.<pid>.<n>.tmp` must be before a save of the same key removes it (D416). One hour: a live
/// saver writes and renames its temp file in seconds at most, even at Breeze's estimated 270 MB (D414; unmeasured).
const STALE_TEMP_AGE: std::time::Duration = std::time::Duration::from_secs(60 * 60);

/// Remove the temp files of `path`'s own key (`<key>.<pid>.<n>.tmp` beside it) last modified more than `max_age`
/// ago. Any failure is ignored: the cleanup never makes a save fail. Other keys' temp files and other files stay.
fn remove_stale_temps(path: &std::path::Path, max_age: std::time::Duration) {
    let (Some(dir), Some(key)) = (
        path.parent(),
        path.file_stem().and_then(|stem| stem.to_str()),
    ) else {
        return;
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(middle) = name
            .to_str()
            .and_then(|name| name.strip_prefix(key))
            .and_then(|rest| rest.strip_prefix('.'))
            .and_then(|rest| rest.strip_suffix(".tmp"))
        else {
            continue;
        };
        let own = middle
            .split_once('.')
            .is_some_and(|(pid, n)| is_number(pid) && is_number(n));
        if !own {
            continue;
        }
        let old = entry
            .metadata()
            .and_then(|meta| meta.modified())
            .ok()
            .and_then(|time| time.elapsed().ok())
            .is_some_and(|age| age > max_age);
        if old {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

fn is_number(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
}

/// Write `blob` and `index` to `path` through a temp file in the same directory and a rename: a concurrent writer
/// loses additions at worst (the last rename wins), and a failed write leaves the old file in place.
fn write_file(
    path: PathBuf,
    blob: &[u8],
    index: &HashSet<Identity>,
    driver: &(String, String),
) -> Result<PipelineCacheSave, Error> {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let fail = |error: std::io::Error| Error::PipelineCacheSave {
        path: path.clone(),
        reason: error.to_string(),
    };
    let bytes = encode(driver, index, blob);
    let temp = path.with_extension(format!(
        "{}.{}.tmp",
        std::process::id(),
        COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(fail)?;
    }
    let written = std::fs::write(&temp, &bytes).and_then(|()| std::fs::rename(&temp, &path));
    if let Err(error) = written {
        let _ = std::fs::remove_file(&temp);
        return Err(fail(error));
    }
    remove_stale_temps(&path, STALE_TEMP_AGE);
    Ok(PipelineCacheSave {
        path: Some(path),
        bytes: bytes.len() as u64,
        entries: index.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_round_trips_and_every_damage_is_refused() {
        let driver = ("drv".to_owned(), "info".to_owned());
        let index: HashSet<Identity> = [
            ("k1".into(), "main".into(), false),
            ("k1".into(), "main".into(), true),
        ]
        .into_iter()
        .collect();
        let file = encode(&driver, &index, b"blob bytes");
        assert_eq!(parse(&file, &driver), Some((index, &b"blob bytes"[..])));
        assert!(parse(&file, &("other".to_owned(), "info".to_owned())).is_none());
        for cut in 0..file.len() {
            assert!(parse(&file[..cut], &driver).is_none(), "truncated to {cut}");
        }
        let last = file.len() - 1;
        let mut flipped = file.clone();
        flipped[last] ^= 1;
        assert!(parse(&flipped, &driver).is_none(), "checksum");
    }

    /// A save is skipped only when the file on disk is known and the index has not grown past it: an unknown file
    /// (`Empty`, `Rejected`) is always written, a `Loaded` file with nothing new is not, and a new identity or a
    /// finished save moves the decision.
    #[test]
    fn a_save_is_skipped_only_when_the_file_already_holds_the_whole_index() {
        let identity = |key: &str| (key.to_owned(), "main".to_owned(), false);
        let mut cache = DiskCache::default();
        assert_eq!(cache.unchanged_entries(), None, "no valid file known");
        cache.on_disk = Some(2);
        cache.loaded = [identity("a"), identity("b")].into_iter().collect();
        assert_eq!(cache.unchanged_entries(), Some(2), "loaded, only hits");
        cache.built.insert(identity("a"));
        assert_eq!(
            cache.unchanged_entries(),
            Some(2),
            "a rebuilt known identity"
        );
        cache.built.insert(identity("c"));
        assert_eq!(cache.index_len(), 3);
        assert_eq!(cache.unchanged_entries(), None, "a new identity");
        cache.begin_save();
        cache.finish_save(Some(3));
        assert_eq!(cache.unchanged_entries(), Some(3), "after the save");
        cache.begin_save();
        cache.finish_save(None);
        assert_eq!(
            cache.unchanged_entries(),
            Some(3),
            "a skipped or failed save"
        );
    }

    /// Saves of one device that overlap forget the file: their renames may land in either order, so the next save
    /// writes. A save alone after them is trusted again.
    #[test]
    fn overlapping_saves_make_the_next_save_write() {
        let mut cache = DiskCache {
            loaded: [("a".to_owned(), "main".to_owned(), false)]
                .into_iter()
                .collect(),
            on_disk: Some(1),
            ..DiskCache::default()
        };
        cache.begin_save();
        cache.begin_save();
        cache.finish_save(Some(1));
        assert_eq!(cache.unchanged_entries(), None, "one still in flight");
        cache.finish_save(Some(1));
        assert_eq!(cache.unchanged_entries(), None, "after the overlap");
        cache.begin_save();
        cache.finish_save(Some(1));
        assert_eq!(cache.unchanged_entries(), Some(1), "a lone save");
    }

    /// A parent that is a file cannot be a directory: the save fails as its own variant, naming the path (D415).
    #[test]
    fn a_save_under_a_file_is_a_pipeline_cache_save_error() {
        let parent = std::env::temp_dir().join(format!("gust-pcache-unit-{}", std::process::id()));
        std::fs::write(&parent, b"not a directory").unwrap();
        let target = parent.join("key.gustpc");
        let driver = ("drv".to_owned(), "info".to_owned());
        let error = write_file(target.clone(), b"blob", &HashSet::new(), &driver)
            .expect_err("a file is not a directory");
        let _ = std::fs::remove_file(&parent);
        match &error {
            Error::PipelineCacheSave { path, reason } => {
                assert_eq!(path, &target);
                assert!(!reason.is_empty());
            }
            other => panic!("expected PipelineCacheSave, got {other:?}"),
        }
        assert!(
            error
                .to_string()
                .starts_with("could not save the pipeline cache to `")
        );
    }

    /// Only an old temp file of the saved key is removed (D416); a fresh one, another key's and other files stay.
    #[test]
    fn a_save_removes_only_old_temp_files_of_its_own_key() {
        let dir = std::env::temp_dir().join(format!("gust-pcache-stale-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let old = std::time::SystemTime::now() - 2 * STALE_TEMP_AGE;
        let make = |name: &str, time: std::time::SystemTime| {
            let file = std::fs::File::create(dir.join(name)).unwrap();
            file.set_modified(time).unwrap();
        };
        make("key.11.0.tmp", old);
        make("key.12.3.tmp", std::time::SystemTime::now());
        make("other.11.0.tmp", old);
        make("key2.11.0.tmp", old);
        make("key.notes.tmp", old);
        make("key.txt", old);
        let driver = ("drv".to_owned(), "info".to_owned());
        write_file(dir.join("key.gustpc"), b"blob", &HashSet::new(), &driver).unwrap();
        let kept = |name: &str| dir.join(name).exists();
        let removed = !kept("key.11.0.tmp");
        let fresh = kept("key.12.3.tmp");
        let others = [
            "other.11.0.tmp",
            "key2.11.0.tmp",
            "key.notes.tmp",
            "key.txt",
            "key.gustpc",
        ]
        .iter()
        .all(|name| kept(name));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(removed, "old temp of the same key");
        assert!(fresh, "fresh temp of the same key");
        assert!(others, "another key's temps and unrelated files");
    }
}
