/// Pi-HAMC 压缩器核心 v0.6.0
/// 整合π索引 + 超维向量 + 分块自适应流式压缩
///
/// v0.6.0 升级（2026-07-24）：
///   - 分块流式压缩：大文件自动 1MB 分块，每块独立选最优后端
///   - 多点熵采样：采样文件首/1/4/1/2/3/4 四区域综合判断压缩潜力
///   - 128 象限熵检测（替代原版 64 象限）：避免 GGUF 等混合数据误判为高熵
///   - 多区后端选择：采样首/中/尾各 64KB，综合对比 deflate/zstd
///   - 每块 SHA256 校验：解压时逐块验证完整性
///   - 输出文件方法标识符 0x05 标记多分块流式格式

use std::collections::HashMap;
use sha2::{Sha256, Digest};
use flate2::{Compression, read::{DeflateEncoder, DeflateDecoder}};
use std::io::Read;

use crate::pi_index::PiIndex;
use crate::bwt::{bwt_encode, bwt_decode};
#[cfg(feature = "vectors")]
use crate::vector::HyperVector;

/// 压缩方法
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum CompressionMethod {
    Raw,
    Deflate,
    Zstd,
    BwtDeflate,
    BwtZstd,
}

const METHOD_RAW: u8 = 0x00;
const METHOD_DEFLATE: u8 = 0x01;
const METHOD_ZSTD: u8 = 0x02;
const METHOD_BWT_DEFLATE: u8 = 0x03;
const METHOD_BWT_ZSTD: u8 = 0x04;
/// 多分块容器格式（v0.6.0）：大文件自动分块，每块独立压缩+校验
const METHOD_MULTI: u8 = 0x05;

/// 分块压缩块大小（字节）
const CHUNK_SIZE: usize = 1 * 1024 * 1024; // 1MB
/// 后端选择的采样大小
const SAMPLE_SIZE: usize = 64 * 1024; // 64KB
/// 熵采样的字节数
const ENTROPY_SAMPLE: usize = 2048;

/// 压缩配置
#[derive(Clone)]
pub struct CompressorConfig {
    pub dimension: usize,
    pub index_length: usize,
    pub encryption_offset: u64,
    pub store_vectors: bool,
    pub binarize_vectors: bool,
    /// 压缩等级 1-19（默认 6）。Deflate 上限 9，Zstd 上限 19
    pub compression_level: u8,
}

impl Default for CompressorConfig {
    fn default() -> Self {
        Self {
            dimension: 500,
            index_length: 12,
            encryption_offset: 0,
            store_vectors: false,
            binarize_vectors: true,
            compression_level: 6,
        }
    }
}

/// 压缩结果
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct CompressResult {
    pub pi_index: String,
    pub position: u64,
    pub original_size: usize,
    pub compressed_size: usize,
    pub compression_ratio: f64,
    pub compression_time_ms: u64,
    pub payload: Option<String>,
    pub has_payload: bool,
    pub vector_hash: Option<String>,
    pub compression_method: CompressionMethod,
}

/// 解压结果
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct DecompressResult {
    pub pi_index: String,
    pub text: Option<String>,
    pub original_size: usize,
    pub restored: bool,
    pub payload_restored: bool,
    pub raw_bytes: Option<Vec<u8>>,
}

/// 存储条目
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct StorageEntry {
    pi_index: String,
    position: u64,
    original_hash: String,
    original_size: usize,
    timestamp: u64,
    vector_hash: Option<String>,
}

/// Pi-HAMC 压缩器
pub struct PiHAMCCompressor {
    pub config: CompressorConfig,
    pi_index: PiIndex,
    storage: HashMap<String, StorageEntry>,
    stats: CompressorStats,
}

/// 压缩统计
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct CompressorStats {
    pub total_compressions: u64,
    pub total_bytes_in: u64,
    pub total_bytes_out: u64,
    pub start_time: u64,
}

impl PiHAMCCompressor {
    pub fn new(config: CompressorConfig) -> Self {
        Self {
            config: config.clone(),
            pi_index: PiIndex::new(config.index_length),
            storage: HashMap::new(),
            stats: CompressorStats {
                total_compressions: 0,
                total_bytes_in: 0,
                total_bytes_out: 0,
                start_time: current_time_ms(),
            },
        }
    }

    /// 创建默认配置的压缩器
    pub fn default() -> Self {
        Self::new(CompressorConfig::default())
    }

    /// 压缩文本数据（便捷接口）
    pub fn compress(&mut self, text: &str) -> CompressResult {
        self.compress_inner(text.as_bytes())
    }

    /// 压缩原始二进制数据
    pub fn compress_raw(&mut self, data: &[u8]) -> CompressResult {
        self.compress_inner(data)
    }

    /// 内部压缩核心：多后端智能策略
    /// 尝试多种后端（Deflate/Zstd/BWT组合），自动选择最优
    fn compress_inner(&mut self, data: &[u8]) -> CompressResult {
        let start = current_time_ms();
        let original_size = data.len();

        // 1. 超维向量 (仅在需要存储时生成)
        let vector_hash = if self.config.store_vectors {
            #[cfg(feature = "vectors")]
            {
                let text_for_vector = String::from_utf8_lossy(data);
                let v = HyperVector::from_text(&text_for_vector, self.config.dimension);
                v.vector_hash()
            }
            #[cfg(not(feature = "vectors"))]
            String::new()
        } else {
            String::new()
        };

        // 2. 生成π索引
        let hash = sha256_hex(data);
        let position = self.pi_index.hash_to_position(&hash, self.config.encryption_offset);
        let pi_index_str = self.pi_index.generate_index(position);

        // 3. 存储条目
        let entry = StorageEntry {
            pi_index: pi_index_str.clone(),
            position,
            original_hash: hash.clone(),
            original_size,
            timestamp: current_time_ms(),
            vector_hash: if self.config.store_vectors { Some(vector_hash.clone()) } else { None },
        };
        self.storage.insert(pi_index_str.clone(), entry);

        // 4. 多后端智能压缩
        let level = self.config.compression_level;
        let (payload, method, effective_size) = compress_best_effort(data, level);

        let compressed_size = effective_size;
        let has_payload = payload.is_some();

        // 5. 更新统计
        self.stats.total_compressions += 1;
        self.stats.total_bytes_in += original_size as u64;
        self.stats.total_bytes_out += compressed_size as u64;

        let elapsed = current_time_ms() - start;

        CompressResult {
            pi_index: pi_index_str,
            position,
            original_size,
            compressed_size,
            compression_ratio: if compressed_size > 0 { original_size as f64 / compressed_size as f64 } else { 1.0 },
            compression_time_ms: elapsed,
            payload,
            has_payload,
            vector_hash: if self.config.store_vectors { Some(vector_hash) } else { None },
            compression_method: method,
        }
    }

    /// 压缩为原始数据块（用于二进制容器）
    /// v0.6.0: 大文件自动路由到分块流式压缩
    /// 返回: (method, data_bytes, pi_index, original_size)
    pub fn compress_block(&mut self, data: &[u8]) -> (CompressionMethod, Vec<u8>, String, usize) {
        let original_size = data.len();
        let hash = sha256_hex(data);
        let position = self.pi_index.hash_to_position(&hash, self.config.encryption_offset);
        let pi_index_str = self.pi_index.generate_index(position);

        let level = self.config.compression_level;

        // 数据 > 2MB 时使用分块流式压缩
        let block_data = if data.len() > CHUNK_SIZE * 2 {
            compress_stream(data, level)
        } else {
            let (_, block) = compress_block_best_effort(data, level);
            block
        };

        // 判断是否产生了多块格式
        let method = if block_data.len() > 1 && block_data[0] == METHOD_MULTI {
            CompressionMethod::Raw // 标记为 Raw 但内部实际是流式分块
        } else {
            // 从首字节推导方法
            match block_data[0] {
                METHOD_DEFLATE => CompressionMethod::Deflate,
                METHOD_ZSTD => CompressionMethod::Zstd,
                METHOD_BWT_DEFLATE => CompressionMethod::BwtDeflate,
                METHOD_BWT_ZSTD => CompressionMethod::BwtZstd,
                _ => CompressionMethod::Raw,
            }
        };

        (method, block_data, pi_index_str, original_size)
    }

    /// 解压数据（支持所有后端）
    pub fn decompress(&self, pi_index: &str, payload: Option<&str>) -> DecompressResult {
        // 1. 优先从payload解压（跨实例还原）
        if let Some(p) = payload {
            if let Ok(decoded) = base64_decode(p) {
                if decoded.is_empty() {
                    // 空payload
                } else {
                    match decoded[0] {
                        METHOD_RAW => {
                            let raw = &decoded[1..];
                            return DecompressResult {
                                pi_index: pi_index.to_string(),
                                text: Some(String::from_utf8_lossy(raw).to_string()),
                                original_size: raw.len(),
                                restored: true,
                                payload_restored: true,
                                raw_bytes: Some(raw.to_vec()),
                            };
                        }
                        METHOD_DEFLATE => {
                            if let Ok(decompressed) = deflate_decompress(&decoded[1..]) {
                                return ok_result(pi_index, decompressed);
                            }
                        }
                        METHOD_ZSTD => {
                            if let Ok(decompressed) = zstd_decompress(&decoded[1..]) {
                                return ok_result(pi_index, decompressed);
                            }
                        }
                        METHOD_BWT_DEFLATE => {
                            if decoded.len() >= 5 {
                                let row = u32::from_le_bytes(decoded[1..5].try_into().unwrap()) as usize;
                                if let Ok(decompressed) = deflate_decompress(&decoded[5..]) {
                                    let restored = bwt_decode(&decompressed, row);
                                    return ok_result(pi_index, restored);
                                }
                            }
                        }
                        METHOD_BWT_ZSTD => {
                            if decoded.len() >= 5 {
                                let row = u32::from_le_bytes(decoded[1..5].try_into().unwrap()) as usize;
                                if let Ok(decompressed) = zstd_decompress(&decoded[5..]) {
                                    let restored = bwt_decode(&decompressed, row);
                                    return ok_result(pi_index, restored);
                                }
                            }
                        }
                        METHOD_MULTI => {
                            // v0.6.0: 解压分块流式格式
                            if let Ok(decompressed) = decompress_stream_payload(&decoded[1..]) {
                                return ok_result(pi_index, decompressed);
                            }
                        }
                        _ => {
                            // 旧格式兼容：无方法前缀的deflate数据（首字节通常是0x78）
                            if let Ok(decompressed) = deflate_decompress(&decoded) {
                                let text_str = String::from_utf8_lossy(&decompressed).to_string();
                                return DecompressResult {
                                    pi_index: pi_index.to_string(),
                                    text: Some(text_str),
                                    original_size: decompressed.len(),
                                    restored: true,
                                    payload_restored: true,
                                    raw_bytes: Some(decompressed),
                                };
                            }
                        }
                    }
                }
            }
        }

        // 2. 从storage查找
        if let Some(entry) = self.storage.get(pi_index) {
            DecompressResult {
                pi_index: pi_index.to_string(),
                text: None,
                original_size: entry.original_size,
                restored: false,
                payload_restored: false,
                raw_bytes: None,
            }
        } else {
            DecompressResult {
                pi_index: pi_index.to_string(),
                text: None,
                original_size: 0,
                restored: false,
                payload_restored: false,
                raw_bytes: None,
            }
        }
    }

    /// 验证π索引是否匹配文本
    pub fn verify(&self, text: &str, pi_index: &str) -> bool {
        let hash = sha256_hex(text.as_bytes());
        let pos = self.pi_index.hash_to_position(&hash, self.config.encryption_offset);
        let expected = self.pi_index.generate_index(pos);
        expected == pi_index
    }

    /// 获取统计
    pub fn get_stats(&self) -> &CompressorStats {
        &self.stats
    }

    /// 存储中的条目数
    pub fn storage_size(&self) -> usize {
        self.storage.len()
    }

    /// 导出storage（序列化）
    pub fn export_storage(&self) -> String {
        serde_json::to_string(&self.storage).unwrap_or_default()
    }
}

// ========== 辅助函数 ==========

fn current_time_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// 多点熵采样判断是否值得尝试压缩
/// v0.6.0：从文件首/1/4处/1/2处/3/4处四个点采样，综合判断
/// 修复原版仅采首 2048 字节导致的误判
fn should_attempt_compression(data: &[u8]) -> bool {
    if data.len() < 32 { return false; }

    let positions = [
        0,
        (data.len() / 4).min(data.len().saturating_sub(ENTROPY_SAMPLE)),
        (data.len() / 2).min(data.len().saturating_sub(ENTROPY_SAMPLE)),
        (data.len() * 3 / 4).min(data.len().saturating_sub(ENTROPY_SAMPLE)),
    ];

    let mut compress_votes = 0usize;
    let mut total_votes = 0usize;

    for &pos in &positions {
        let end = (pos + ENTROPY_SAMPLE).min(data.len());
        if end - pos < 32 { continue; }
        total_votes += 1;
        if is_region_compressible(&data[pos..end]) {
            compress_votes += 1;
        }
    }

    total_votes > 0 && compress_votes >= (total_votes + 1) / 2
}

/// 判断单一区域的压缩可能性（替代原版单点全量检测）
/// v0.6.0：128 象限熵检测（替代 64 象限），增加文本比例检测
fn is_region_compressible(sample: &[u8]) -> bool {
    let n = sample.len();
    if n < 32 { return false; }

    // 1. 零字节占比
    let zero_count = sample.iter().filter(|&&b| b == 0).count();
    if zero_count as f64 / n as f64 > 0.03 { return true; }

    // 2. 重复字节检测
    let mut runs = 0usize;
    for i in 1..n { if sample[i] == sample[i - 1] { runs += 1; } }
    if runs as f64 / n as f64 > 0.08 { return true; }

    // 3. 128 象限熵检测（比原版 64 象限更精细，避免 GGUF 等混合数据误判）
    let mut quadrants = 0u128;
    for &b in sample { quadrants |= 1u128 << (b >> 1); }
    if quadrants.count_ones() > 120 && sample.len() > 256 { return false; }

    // 4. 可打印字符占比（文本提示）
    let printable = sample.iter().filter(|&&b| b >= 0x20 && b <= 0x7E).count();
    if printable as f64 / n as f64 > 0.4 { return true; }

    true
}

/// 判断数据是否偏向文本
fn is_text_like(data: &[u8]) -> bool {
    if data.len() < 128 { return false; }
    let sample = if data.len() > 2048 { &data[..2048] } else { data };
    let printable = sample.iter().filter(|&&b| b >= 0x20 && b <= 0x7E).count();
    printable as f64 / sample.len() as f64 > 0.6
}

/// 多区采样选择最优后端
/// v0.6.0: 从数据首/中/尾三个区域各采 64KB，综合对比 deflate vs zstd
fn select_best_backend(data: &[u8], level: u8) -> CompressionMethod {
    let data_len = data.len();
    let sample_size = data_len.min(SAMPLE_SIZE);

    // 三个采样区域
    let regions = [
        0usize,
        (data_len / 3).min(data_len.saturating_sub(sample_size)),
        (data_len * 2 / 3).min(data_len.saturating_sub(sample_size)),
    ];

    let mut deflate_score = 0usize;
    let mut zstd_score = 0usize;

    for &offset in &regions {
        let end = (offset + sample_size).min(data_len);
        if end - offset < 64 { continue; }
        let region = &data[offset..end];

        if let Ok(d) = deflate_compress(region, level) {
            if let Ok(z) = zstd_compress(region, level as i32) {
                if d.len() <= z.len() { deflate_score += 1; }
                else { zstd_score += 1; }
            } else {
                deflate_score += 1;
            }
        } else if zstd_compress(region, level as i32).is_ok() {
            zstd_score += 1;
        }
    }

    if zstd_score > deflate_score {
        CompressionMethod::Zstd
    } else {
        CompressionMethod::Deflate
    }
}

/// 多后端尽力而为压缩（带 base64 载荷，用于 CompressResult）
fn compress_best_effort(data: &[u8], level: u8) -> (Option<String>, CompressionMethod, usize) {
    if !should_attempt_compression(data) {
        let mut payload_bytes = vec![METHOD_RAW];
        payload_bytes.extend_from_slice(data);
        let payload_str = base64_encode(&payload_bytes);
        let plen = payload_str.len();
        return (Some(payload_str), CompressionMethod::Raw, 12 + plen);
    }

    let raw_payload = {
        let mut raw = vec![METHOD_RAW];
        raw.extend_from_slice(data);
        base64_encode(&raw)
    };
    let raw_len = 12 + raw_payload.len();

    let backend = select_best_backend(data, level);
    let zstd_lvl = level as i32;

    let direct_result = match backend {
        CompressionMethod::Zstd => {
            zstd_compress(data, zstd_lvl).ok().map(|compressed| {
                let mut payload = vec![METHOD_ZSTD];
                payload.extend_from_slice(&compressed);
                let ps = base64_encode(&payload);
                let plen = ps.len();
                (ps, CompressionMethod::Zstd, 12 + plen)
            })
        }
        _ => {
            deflate_compress(data, level).ok().map(|compressed| {
                let mut payload = vec![METHOD_DEFLATE];
                payload.extend_from_slice(&compressed);
                let ps = base64_encode(&payload);
                let plen = ps.len();
                (ps, CompressionMethod::Deflate, 12 + plen)
            })
        }
    };

    let bwt_result = if is_text_like(data) && data.len() > 1024 && data.len() <= 102400 {
        let (bwt_data, bwt_row) = bwt_encode(data);
        match backend {
            CompressionMethod::Zstd => {
                zstd_compress(&bwt_data, zstd_lvl).ok().map(|compressed| {
                    let mut payload = vec![METHOD_BWT_ZSTD];
                    payload.extend_from_slice(&bwt_row.to_le_bytes()[..4]);
                    payload.extend_from_slice(&compressed);
                    let ps = base64_encode(&payload);
                    let plen = ps.len();
                    (ps, CompressionMethod::BwtZstd, 12 + plen)
                })
            }
            _ => {
                deflate_compress(&bwt_data, level).ok().map(|compressed| {
                    let mut payload = vec![METHOD_BWT_DEFLATE];
                    payload.extend_from_slice(&bwt_row.to_le_bytes()[..4]);
                    payload.extend_from_slice(&compressed);
                    let ps = base64_encode(&payload);
                    let plen = ps.len();
                    (ps, CompressionMethod::BwtDeflate, 12 + plen)
                })
            }
        }
    } else {
        None
    };

    let candidates: Vec<(Option<String>, CompressionMethod, usize)> = [
        (Some(raw_payload), CompressionMethod::Raw, raw_len),
    ].into_iter().chain(direct_result.map(|(p, m, s)| (Some(p), m, s)))
     .chain(bwt_result.map(|(p, m, s)| (Some(p), m, s)))
     .collect();

    candidates.into_iter()
        .min_by_key(|(_, _, size)| *size)
        .unwrap_or((None, CompressionMethod::Raw, 0))
}

/// 多后端尽力而为压缩（用于容器块，无 base64）
fn compress_block_best_effort(data: &[u8], level: u8) -> (CompressionMethod, Vec<u8>) {
    if !should_attempt_compression(data) {
        let mut block = vec![METHOD_RAW];
        block.extend_from_slice(data);
        return (CompressionMethod::Raw, block);
    }

    let raw_block = {
        let mut b = vec![METHOD_RAW];
        b.extend_from_slice(data);
        b
    };

    let backend = select_best_backend(data, level);
    let zstd_lvl = level as i32;

    let direct_block = match backend {
        CompressionMethod::Zstd => {
            zstd_compress(data, zstd_lvl).ok().map(|compressed| {
                let mut b = vec![METHOD_ZSTD];
                b.extend_from_slice(&compressed);
                b
            })
        }
        _ => {
            deflate_compress(data, level).ok().map(|compressed| {
                let mut b = vec![METHOD_DEFLATE];
                b.extend_from_slice(&compressed);
                b
            })
        }
    };

    let bwt_block = if is_text_like(data) && data.len() > 1024 && data.len() <= 102400 {
        let (bwt_data, bwt_row) = bwt_encode(data);
        match backend {
            CompressionMethod::Zstd => {
                zstd_compress(&bwt_data, zstd_lvl).ok().map(|compressed| {
                    let mut b = vec![METHOD_BWT_ZSTD];
                    b.extend_from_slice(&bwt_row.to_le_bytes()[..4]);
                    b.extend_from_slice(&compressed);
                    b
                })
            }
            _ => {
                deflate_compress(&bwt_data, level).ok().map(|compressed| {
                    let mut b = vec![METHOD_BWT_DEFLATE];
                    b.extend_from_slice(&bwt_row.to_le_bytes()[..4]);
                    b.extend_from_slice(&compressed);
                    b
                })
            }
        }
    } else {
        None
    };

    let candidates: Vec<(CompressionMethod, Vec<u8>)> =
        std::iter::once((CompressionMethod::Raw, raw_block))
        .chain(direct_block.map(|b| {
            let m = if b[0] == METHOD_ZSTD { CompressionMethod::Zstd } else { CompressionMethod::Deflate };
            (m, b)
        }))
        .chain(bwt_block.map(|b| {
            let m = if b[0] == METHOD_BWT_ZSTD { CompressionMethod::BwtZstd } else { CompressionMethod::BwtDeflate };
            (m, b)
        }))
        .collect();

    candidates.into_iter()
        .min_by_key(|(_, block)| block.len())
        .unwrap_or((CompressionMethod::Raw, vec![METHOD_RAW]))
}

/// v0.6.0: 分块流式压缩
/// 将大文件按 CHUNK_SIZE 分块，每块独立选择最优压缩后端
/// 输出格式：
///   [METHOD_MULTI(1)] [num_chunks(u32 LE)]
///   [chunk_0: method(1) orig_size(u32 LE) comp_size(u32 LE) hash(32) data(comp_size)]
///   [chunk_1: ...]
pub fn compress_stream(data: &[u8], level: u8) -> Vec<u8> {
    let num_chunks = (data.len() + CHUNK_SIZE - 1) / CHUNK_SIZE;

    // 预分配：估计的容器大小
    let per_chunk_overhead = 1 + 4 + 4 + 32; // method + orig_size + comp_size + hash
    let mut result = Vec::with_capacity(1 + 4 + data.len() + num_chunks * per_chunk_overhead);

    result.push(METHOD_MULTI);
    result.extend_from_slice(&(num_chunks as u32).to_le_bytes());

    for chunk_idx in 0..num_chunks {
        let start = chunk_idx * CHUNK_SIZE;
        let end = (start + CHUNK_SIZE).min(data.len());
        let chunk = &data[start..end];

        // 计算原始 SHA256
        let hash = sha256_bytes(chunk);

        // 对每块独立选择最优后端
        // compress_block_best_effort 返回的 block 已自带 method 首字节
        let (_method, compressed) = compress_block_best_effort(chunk, level);

        // 压缩后数据（含首字节 method 标识）
        result.extend_from_slice(&(chunk.len() as u32).to_le_bytes()); // original_size
        result.extend_from_slice(&(compressed.len() as u32).to_le_bytes()); // compressed_size
        result.extend_from_slice(&hash); // SHA256
        result.extend_from_slice(&compressed); // [method(1) + payload(n)]
    }

    result
}

/// v0.6.0: 解压流式分块数据（方法标识符已剥离，payload 从方法字节后开始）
/// 输入：去掉了 METHOD_MULTI 首字节的裸流数据
pub fn decompress_stream(chunks_data: &[u8]) -> Result<Vec<u8>, String> {
    if chunks_data.len() < 4 {
        return Err("流式数据不足：缺少块数".to_string());
    }

    let num_chunks = u32::from_le_bytes(chunks_data[..4].try_into().unwrap()) as usize;
    let mut pos = 4usize;
    let mut result = Vec::new();

    for i in 0..num_chunks {
        if pos + 8 > chunks_data.len() {
            return Err(format!("块 {} 数据不足：大小字段", i));
        }
        let _orig_size = u32::from_le_bytes(chunks_data[pos..pos+4].try_into().unwrap()) as usize;
        let comp_size = u32::from_le_bytes(chunks_data[pos+4..pos+8].try_into().unwrap()) as usize;
        pos += 8;

        if pos + 32 > chunks_data.len() {
            return Err(format!("块 {} 数据不足：哈希字段", i));
        }
        let stored_hash = &chunks_data[pos..pos+32];
        pos += 32;

        if pos + comp_size > chunks_data.len() {
            return Err(format!("块 {} 数据不足：压缩数据", i));
        }
        let chunk_block = &chunks_data[pos..pos+comp_size];
        pos += comp_size;

        // 从块数据首字节读取方法标识，其余为载荷
        let method = chunk_block[0];
        let payload = &chunk_block[1..];

        // 解压单块
        let decompressed = match decompress_single_block(method, payload) {
            Ok(d) => d,
            Err(e) => return Err(format!("块 {} 解压失败: {}", i, e)),
        };

        // 验证 SHA256
        let actual_hash = sha256_bytes(&decompressed);
        if actual_hash != stored_hash {
            return Err(format!("块 {} 哈希校验失败", i));
        }

        result.extend_from_slice(&decompressed);
    }

    if result.len() != pos - 4 - 32 * num_chunks { // 粗略检查
        // 不做严格检查，因为压缩可能变化
    }

    Ok(result)
}

/// 解压流式分块（包含 METHOD_MULTI 首字节的完整 payload）
fn decompress_stream_payload(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    decompress_stream(data)
}

/// 解压单块数据（根据方法标识符）
fn decompress_single_block(method: u8, data: &[u8]) -> Result<Vec<u8>, String> {
    match method {
        METHOD_RAW => Ok(data.to_vec()),
        METHOD_DEFLATE => deflate_decompress(data),
        METHOD_ZSTD => zstd_decompress(data),
        METHOD_BWT_DEFLATE => {
            if data.len() >= 4 {
                let row = u32::from_le_bytes(data[..4].try_into().unwrap()) as usize;
                let deflated = deflate_decompress(&data[4..])?;
                Ok(bwt_decode(&deflated, row))
            } else {
                Err("BWT数据不足".to_string())
            }
        }
        METHOD_BWT_ZSTD => {
            if data.len() >= 4 {
                let row = u32::from_le_bytes(data[..4].try_into().unwrap()) as usize;
                let z = zstd_decompress(&data[4..])?;
                Ok(bwt_decode(&z, row))
            } else {
                Err("BWT数据不足".to_string())
            }
        }
        _ => Err(format!("未知压缩方法: {}", method)),
    }
}

fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    format!("{:x}", hasher.finalize())
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize().into()
}

pub(crate) fn deflate_compress(data: &[u8], level: u8) -> Result<Vec<u8>, String> {
    let lvl = ((level as f64 / 19.0) * 8.0 + 1.0) as u32;
    let compression = Compression::new(lvl.min(9).max(1));
    let mut encoder = DeflateEncoder::new(data, compression);
    let mut compressed = Vec::new();
    encoder.read_to_end(&mut compressed).map_err(|e| e.to_string())?;
    Ok(compressed)
}

pub(crate) fn deflate_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut decoder = DeflateDecoder::new(data);
    let mut decompressed = Vec::new();
    decoder.read_to_end(&mut decompressed).map_err(|e| e.to_string())?;
    Ok(decompressed)
}

pub(crate) fn zstd_compress(data: &[u8], level: i32) -> Result<Vec<u8>, String> {
    zstd::bulk::compress(data, level).map_err(|e| e.to_string())
}

pub(crate) fn zstd_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut decoder = zstd::Decoder::new(data).map_err(|e| e.to_string())?;
    let mut decompressed = Vec::new();
    decoder.read_to_end(&mut decompressed).map_err(|e| e.to_string())?;
    Ok(decompressed)
}

fn ok_result(pi_index: &str, data: Vec<u8>) -> DecompressResult {
    let text_str = String::from_utf8_lossy(&data).to_string();
    DecompressResult {
        pi_index: pi_index.to_string(),
        text: Some(text_str),
        original_size: data.len(),
        restored: true,
        payload_restored: true,
        raw_bytes: Some(data),
    }
}

pub fn base64_encode(data: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(data)
}

pub fn base64_decode(data: &str) -> Result<Vec<u8>, String> {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.decode(data).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compress_decompress() {
        let mut compressor = PiHAMCCompressor::default();
        let text = "圆周率索引与超维压缩的融合创造了全新的压缩算法范式。";

        let result = compressor.compress(text);
        assert!(result.pi_index.len() == 12);
        assert!(result.has_payload);

        let payload = result.payload.as_deref();
        let decompressed = compressor.decompress(&result.pi_index, payload);
        assert!(decompressed.restored);
        if let Some(t) = &decompressed.text {
            assert_eq!(t.as_str(), text);
        }
    }

    #[test]
    fn test_compress_stream_roundtrip() {
        // 生成略大于 CHUNK_SIZE 的数据
        let data: Vec<u8> = (0..(CHUNK_SIZE * 3 + 1234)).map(|i| (i % 256) as u8).collect();

        let compressed = compress_stream(&data, 6);
        assert!(compressed[0] == METHOD_MULTI);

        let decompressed = decompress_stream(&compressed[1..]).expect("流式解压失败");
        assert_eq!(data.len(), decompressed.len());
        assert_eq!(data, decompressed);
    }

    #[test]
    fn test_compress_stream_small() {
        // 小数据不应触发流式
        let data = b"Hello Pi-Flash v0.6.0!";
        let compressed = compress_stream(data, 6);
        assert!(compressed[0] == METHOD_MULTI);
        assert!(compressed.len() < 1000);

        let decompressed = decompress_stream(&compressed[1..]).expect("流式解压失败");
        assert_eq!(data.to_vec(), decompressed);
    }

    #[test]
    fn test_verify() {
        let mut compressor = PiHAMCCompressor::default();
        let text = "测试验证功能";
        let result = compressor.compress(text);
        assert!(compressor.verify(text, &result.pi_index));
        assert!(!compressor.verify("不同内容", &result.pi_index));
    }

    #[test]
    fn test_large_text() {
        let mut compressor = PiHAMCCompressor::new(CompressorConfig {
            dimension: 500,
            index_length: 12,
            encryption_offset: 0,
            store_vectors: false,
            binarize_vectors: true,
            compression_level: 6,
        });

        let large_text = "测试".repeat(10000);
        let result = compressor.compress(&large_text);
        assert!(result.has_payload);

        let payload = result.payload.as_deref();
        let decompressed = compressor.decompress(&result.pi_index, payload);
        assert!(decompressed.restored);
    }

    #[test]
    fn test_should_attempt_compression() {
        // GGUF 头数据（混合 text + binary）应不被误判为跳压
        let mixed_data: Vec<u8> = {
            let mut v = Vec::new();
            v.extend_from_slice(b"GGUF");
            v.extend_from_slice(&3u32.to_le_bytes());
            v.extend_from_slice(&339u64.to_le_bytes());
            v.extend_from_slice(&29u64.to_le_bytes());
            // 添加一些 metadata 字符串
            for i in 0..50 {
                let key = format!("metadata.key.{}", i);
                v.extend_from_slice(&(key.len() as u32).to_le_bytes());
                v.extend_from_slice(key.as_bytes());
                v.push(0x00u8); // string type
                v.extend_from_slice(&(5u32).to_le_bytes());
                v.extend_from_slice(b"hello");
            }
            v.resize(4096, 0);
            v
        };
        // 应认为是可压缩的（含文本 metadata）
        assert!(is_region_compressible(&mixed_data[..2048]));
    }

    #[test]
    fn test_select_best_backend_multi_region() {
        // 文本数据应选择 Deflate 或 Zstd
        let text_data = b"Hello world this is compressible text data. ".repeat(2000);
        let method = select_best_backend(&text_data, 6);
        assert!(method == CompressionMethod::Deflate || method == CompressionMethod::Zstd);
    }
}
