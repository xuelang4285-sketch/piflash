/// Pi-HAMC 二进制容器格式
///
/// 文件布局：
/// ┌─────────────────────────────────────────────┐
/// │  Header (28 bytes)                          │
/// ├─────────────────────────────────────────────┤
/// │  BlockTable (29 bytes × N)                  │
/// ├─────────────────────────────────────────────┤
/// │  Block 0 Data (variable)                    │
/// │  Block 1 Data (variable)                    │
/// │  ...                                        │
/// └─────────────────────────────────────────────┘
///
/// 每块存储 method(1B) + 数据，无 base64 编码，
/// 彻底消灭 ~33% 序列化开销。

use std::io::{Read, Write, Seek, SeekFrom};
use std::fs::{File, OpenOptions};
use std::path::Path;

const MAGIC: [u8; 4] = *b"PIHC";
const VERSION: u8 = 1;
const HEADER_SIZE: usize = 28;
const BLOCK_ENTRY_SIZE: usize = 29;
const METHOD_DICT: u8 = 0x05;
const METHOD_ZSTD_DICT: u8 = 0x06;
const METHOD_RAW_LOCAL: u8 = 0x00; // 本地别名，避免依赖 compressor::METHOD_RAW

/// 块大小配置
#[derive(Clone, Copy, Debug)]
pub enum BlockSizeConfig {
    Fixed(usize),
    Adaptive,
}

impl Default for BlockSizeConfig {
    fn default() -> Self {
        Self::Fixed(65536)
    }
}

/// 容器头部
#[derive(Debug, Clone)]
pub struct ContainerHeader {
    pub block_count: u32,
    pub total_original_size: u64,
    pub total_compressed_size: u64,
}

/// 块表条目
#[derive(Debug, Clone)]
pub struct BlockEntry {
    pub method: u8,
    pub original_size: u32,
    pub compressed_size: u32,
    pub data_offset: u64,
    pub pi_index: [u8; 12],
}

/// 容器写入器
pub struct ContainerWriter {
    blocks: Vec<BlockEntry>,
    block_data: Vec<Vec<u8>>,
    original_data: Vec<Vec<u8>>, // 保留原始数据用于字典训练
    total_original: u64,
    total_compressed: u64,
    dictionary: Option<Vec<u8>>,
    block_config: BlockSizeConfig,
}

impl ContainerWriter {
    pub fn new() -> Self {
        Self {
            blocks: Vec::new(),
            block_data: Vec::new(),
            original_data: Vec::new(),
            total_original: 0,
            total_compressed: 0,
            dictionary: None,
            block_config: BlockSizeConfig::default(),
        }
    }

    /// 创建支持字典学习的写入器
    pub fn with_dictionary(config: BlockSizeConfig) -> Self {
        Self {
            blocks: Vec::new(),
            block_data: Vec::new(),
            original_data: Vec::new(),
            total_original: 0,
            total_compressed: 0,
            dictionary: None,
            block_config: config,
        }
    }

    /// 添加一个数据块（已压缩格式）
    /// data 是 [method_byte(1) + payload] 的原始字节
    pub fn add_block(&mut self, data: &[u8], pi_index: &str, original_size: usize) {
        let method = if data.is_empty() { 0 } else { data[0] };
        let compressed_size = data.len() as u32;

        let mut pi_bytes = [0u8; 12];
        let pi_len = pi_index.len().min(12);
        pi_bytes[..pi_len].copy_from_slice(&pi_index.as_bytes()[..pi_len]);

        self.blocks.push(BlockEntry {
            method,
            original_size: original_size as u32,
            compressed_size,
            data_offset: 0,
            pi_index: pi_bytes,
        });
        self.block_data.push(data.to_vec());
        self.original_data.push(Vec::new()); // 无原始数据
        self.total_original += original_size as u64;
        self.total_compressed += compressed_size as u64;
    }

    /// 添加原始数据块（自动压缩，支持字典）
    pub fn add_original_block(&mut self, data: &[u8], pi_index: &[u8; 12], original_size: usize) {
        let pi_bytes = *pi_index;
        self.original_data.push(data.to_vec());

        // 暂存原始未压缩块（后续 train_dictionary 后重新压缩）
        let mut block = vec![METHOD_RAW_LOCAL];
        block.extend_from_slice(data);
        let compressed_size = block.len() as u32;

        self.blocks.push(BlockEntry {
            method: METHOD_RAW_LOCAL,
            original_size: original_size as u32,
            compressed_size,
            data_offset: 0,
            pi_index: pi_bytes,
        });
        self.block_data.push(block);
        self.total_original += original_size as u64;
        self.total_compressed += compressed_size as u64;
    }

    /// 训练字典并重新压缩数据块
    pub fn train_dictionary(&mut self) {
        // 收集小数据块作为训练样本
        let samples: Vec<Vec<u8>> = self.original_data.iter()
            .filter(|d| d.len() >= 64 && d.len() <= 8192)
            .take(100)
            .cloned()
            .collect();

        if samples.len() < 10 {
            return; // 样本不足，跳过字典训练
        }

        // 训练字典（4KB）
        if let Ok(dict) = zstd::dict::from_samples(
            samples.iter().map(|s| s.as_slice()).collect::<Vec<_>>().as_slice(),
            4096
        ) {
            let dict_bytes = dict.to_vec();
            self.dictionary = Some(dict_bytes.clone());

            // 用字典重新压缩所有 < 8KB 的原始块
            for i in 0..self.blocks.len() {
                let orig = &self.original_data[i];
                if orig.is_empty() || orig.len() > 8192 {
                    continue;
                }

                // 尝试带字典的 zstd 压缩
                if let Ok(mut comp) = zstd::bulk::Compressor::with_dictionary(3, &dict_bytes) {
                    if let Ok(compressed) = comp.compress(orig) {
                        if compressed.len() < self.block_data[i].len() - 1 {
                            // 字典压缩更小 → 替换
                            let mut new_block = vec![METHOD_ZSTD_DICT];
                            new_block.extend_from_slice(&compressed);
                            let savings = self.block_data[i].len() as i64 - new_block.len() as i64;
                            self.total_compressed = (self.total_compressed as i64 - savings) as u64;
                            self.block_data[i] = new_block;
                            self.blocks[i].method = METHOD_ZSTD_DICT;
                            self.blocks[i].compressed_size = self.block_data[i].len() as u32;
                        }
                    }
                }
            }
        }
    }

    /// 写入到文件
    pub fn write_to<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;

        // 如果有字典，将其作为块 0
        let has_dict = self.dictionary.is_some();
        let dict_blocks = if has_dict { 1 } else { 0 };
        let n = self.blocks.len() as u32 + dict_blocks;
        let table_size = n as usize * BLOCK_ENTRY_SIZE;

        // 计算数据偏移：header + table
        let data_start = (HEADER_SIZE + table_size) as u64;

        // 写入 header
        let dict_size = self.dictionary.as_ref().map_or(0, |d| d.len() + 1);
        let total_compressed = self.total_compressed + dict_size as u64;
        let header = ContainerHeader {
            block_count: n,
            total_original_size: self.total_original,
            total_compressed_size: total_compressed,
        };
        write_header(&mut file, &header)?;

        // 写入 block table
        let mut data_offset = data_start;
        if let Some(ref dict) = self.dictionary {
            let dict_entry = BlockEntry {
                method: METHOD_DICT,
                original_size: dict.len() as u32,
                compressed_size: dict.len() as u32,
                data_offset,
                pi_index: [0u8; 12],
            };
            write_block_entry(&mut file, &dict_entry, data_offset)?;
            data_offset += dict.len() as u64 + 1;
        }
        for (_i, entry) in self.blocks.iter().enumerate() {
            let size = entry.compressed_size as u64;
            write_block_entry(&mut file, entry, data_offset)?;
            data_offset += size;
        }

        // 写入块数据
        if let Some(ref dict) = self.dictionary {
            let mut dict_block = vec![METHOD_DICT];
            dict_block.extend_from_slice(dict);
            file.write_all(&dict_block)?;
        }
        for (_i, data) in self.block_data.iter().enumerate() {
            file.write_all(data)?;
        }

        // 回去更新 block table 中的偏移
        data_offset = data_start;
        let table_start = HEADER_SIZE as u64;
        for i in 0..(n as usize) {
            let pos = table_start + (i as u64 * BLOCK_ENTRY_SIZE as u64) + 9;
            file.seek(SeekFrom::Start(pos))?;
            file.write_all(&data_offset.to_le_bytes())?;
            // 计算本块大小
            let block_size = if has_dict && i == 0 {
                self.dictionary.as_ref().map_or(0, |d| d.len() as u64 + 1)
            } else {
                let bi = if has_dict { i - 1 } else { i };
                self.block_data[bi].len() as u64
            };
            data_offset += block_size;
        }

        Ok(())
    }
}

/// 容器读取器
pub struct ContainerReader {
    header: ContainerHeader,
    entries: Vec<BlockEntry>,
    file: File,
    dictionary: Option<Vec<u8>>,
}

impl ContainerReader {
    /// 打开容器文件
    pub fn open<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let mut file = OpenOptions::new().read(true).open(path)?;

        // 读 header
        let header = read_header(&mut file)?;

        // 读 block table
        let n = header.block_count as usize;
        let mut entries = Vec::with_capacity(n);
        for _ in 0..n {
            entries.push(read_block_entry(&mut file)?);
        }

        // 检查第一个块是否有字典
        let dictionary = if !entries.is_empty() && entries[0].method == METHOD_DICT {
            let mut dict_data = vec![0u8; entries[0].compressed_size as usize];
            file.seek(SeekFrom::Start(entries[0].data_offset))?;
            file.read_exact(&mut dict_data)?;
            if dict_data.len() > 1 && dict_data[0] == METHOD_DICT {
                Some(dict_data[1..].to_vec())
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self { header, entries, file, dictionary })
    }

    pub fn block_count(&self) -> u32 {
        self.header.block_count
    }

    pub fn total_original_size(&self) -> u64 {
        self.header.total_original_size
    }

    pub fn has_dictionary(&self) -> bool {
        self.dictionary.is_some()
    }

    /// 读取指定块的数据
    /// 返回 (method_byte, data, pi_index_string)
    pub fn read_block(&mut self, index: usize) -> std::io::Result<(u8, Vec<u8>, String)> {
        if index >= self.entries.len() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput,
                "block index out of range"));
        }
        let entry = &self.entries[index];
        let mut data = vec![0u8; entry.compressed_size as usize];
        self.file.seek(SeekFrom::Start(entry.data_offset))?;
        self.file.read_exact(&mut data)?;
        let pi_str = String::from_utf8_lossy(&entry.pi_index).trim_end_matches('\0').to_string();
        Ok((entry.method, data, pi_str))
    }

    /// 解压所有块，返回完整数据
    /// 自动使用并行解压（当 vectors 特性启用时）
    pub fn decompress_all(&mut self) -> std::io::Result<Vec<u8>> {
        let total_size = self.header.total_original_size as usize;
        let dict = self.dictionary.clone();

        // 先读出所有块数据（避免 &mut self 冲突）
        let block_start = if self.entries.first().map_or(false, |e| e.method == METHOD_DICT) { 1 } else { 0 };
        let blocks: Vec<(u8, Vec<u8>)> = (block_start..self.entries.len())
            .map(|i| self.read_block(i).map(|(m, d, _)| (m, d)))
            .collect::<std::io::Result<Vec<_>>>()?;

        // 并行解压
        #[cfg(feature = "vectors")]
        {
            use rayon::prelude::*;
            let decompressed: Vec<std::io::Result<Vec<u8>>> = blocks.into_par_iter()
                .map(|(method, data)| decompress_block_data(method, data, dict.as_deref()))
                .collect();
            let mut result = Vec::with_capacity(total_size);
            for block in decompressed {
                result.extend_from_slice(&block?);
            }
            return Ok(result);
        }

        // 顺序解压（无 vectors 特性）
        #[cfg(not(feature = "vectors"))]
        {
            let mut result = Vec::with_capacity(total_size);
            for (method, data) in blocks {
                result.extend_from_slice(&decompress_block_data(method, data, dict.as_deref())?);
            }
            Ok(result)
        }
    }
}

// ========== 序列化辅助 ==========

fn write_header(file: &mut File, header: &ContainerHeader) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(HEADER_SIZE);
    buf.extend_from_slice(&MAGIC);
    buf.push(VERSION);
    buf.push(0); // flags
    buf.extend_from_slice(&[0u8; 2]); // reserved
    buf.extend_from_slice(&header.block_count.to_le_bytes());
    buf.extend_from_slice(&header.total_original_size.to_le_bytes());
    buf.extend_from_slice(&header.total_compressed_size.to_le_bytes());
    file.write_all(&buf)
}

fn read_header(file: &mut File) -> std::io::Result<ContainerHeader> {
    let mut buf = [0u8; HEADER_SIZE];
    file.read_exact(&mut buf)?;

    if buf[0..4] != MAGIC {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
            format!("not a Pi-HAMC container (magic: {:?})", &buf[0..4])));
    }

    Ok(ContainerHeader {
        block_count: u32::from_le_bytes(buf[8..12].try_into().unwrap()),
        total_original_size: u64::from_le_bytes(buf[12..20].try_into().unwrap()),
        total_compressed_size: u64::from_le_bytes(buf[20..28].try_into().unwrap()),
    })
}

fn write_block_entry(file: &mut File, entry: &BlockEntry, data_offset: u64) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(BLOCK_ENTRY_SIZE);
    buf.push(entry.method);
    buf.extend_from_slice(&entry.original_size.to_le_bytes());
    buf.extend_from_slice(&entry.compressed_size.to_le_bytes());
    buf.extend_from_slice(&data_offset.to_le_bytes());
    buf.extend_from_slice(&entry.pi_index);
    file.write_all(&buf)
}

fn read_block_entry(file: &mut File) -> std::io::Result<BlockEntry> {
    let mut buf = [0u8; BLOCK_ENTRY_SIZE];
    file.read_exact(&mut buf)?;

    Ok(BlockEntry {
        method: buf[0],
        original_size: u32::from_le_bytes(buf[1..5].try_into().unwrap()),
        compressed_size: u32::from_le_bytes(buf[5..9].try_into().unwrap()),
        data_offset: u64::from_le_bytes(buf[9..17].try_into().unwrap()),
        pi_index: {
            let mut pi = [0u8; 12];
            pi.copy_from_slice(&buf[17..29]);
            pi
        },
    })
}

/// 解压单个数据块的辅助函数
fn decompress_block_data(method: u8, data: Vec<u8>, dictionary: Option<&[u8]>) -> std::io::Result<Vec<u8>> {
    use crate::compressor::{deflate_decompress, zstd_decompress};
    use crate::bwt::bwt_decode;

    match method {
        0x00 => { // METHOD_RAW
            if data.len() > 1 {
                Ok(data[1..].to_vec())
            } else {
                Ok(Vec::new())
            }
        }
        0x01 => { // METHOD_DEFLATE
            if data.len() > 1 {
                deflate_decompress(&data[1..])
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))
            } else {
                Ok(Vec::new())
            }
        }
        0x02 => { // METHOD_ZSTD
            if data.len() > 1 {
                zstd_decompress(&data[1..])
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))
            } else {
                Ok(Vec::new())
            }
        }
        0x03 => { // METHOD_BWT_DEFLATE
            if data.len() >= 5 {
                let row = u32::from_le_bytes(data[1..5].try_into().unwrap()) as usize;
                let decompressed = deflate_decompress(&data[5..])
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
                Ok(bwt_decode(&decompressed, row))
            } else {
                Ok(Vec::new())
            }
        }
        0x04 => { // METHOD_BWT_ZSTD
            if data.len() >= 5 {
                let row = u32::from_le_bytes(data[1..5].try_into().unwrap()) as usize;
                let decompressed = zstd_decompress(&data[5..])
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
                Ok(bwt_decode(&decompressed, row))
            } else {
                Ok(Vec::new())
            }
        }
        0x05 => { // METHOD_DICT - should not reach here for data blocks
            Ok(Vec::new())
        }
        0x06 => { // METHOD_ZSTD_DICT
            if data.len() > 1 && dictionary.is_some() {
                let dict = dictionary.unwrap();
                let mut decomp = zstd::bulk::Decompressor::with_dictionary(dict)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
                decomp.decompress(&data[1..], data.len().max(65536))
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))
            } else {
                Ok(Vec::new())
            }
        }
        _ => {
            // 旧格式兼容：无前缀的 deflate 数据
            deflate_decompress(&data)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))
        }
    }
}

/// 自适应块大小：根据数据熵值选择最优分块大小
///
/// 低熵（高可压缩性，如重复数据、结构化数据）→ 大块
/// 高熵（低可压缩性，如随机数据）→ 小块
pub fn estimate_optimal_block_size(data: &[u8]) -> usize {
    if data.len() < 4096 {
        return data.len(); // 小数据不分块
    }

    let sample_size = data.len().min(16384);
    let sample = &data[..sample_size];

    // 快速熵估计
    let mut seen = [false; 256];
    let mut distinct = 0u64;
    for &b in sample {
        if !seen[b as usize] {
            seen[b as usize] = true;
            distinct += 1;
        }
    }

    let entropy_ratio = distinct as f64 / 256.0;
    let zero_count = sample.iter().filter(|&&b| b == 0).count();
    let zero_ratio = zero_count as f64 / sample.len() as f64;

    // 运行长度检测
    let mut runs = 0usize;
    for i in 1..sample.len() {
        if sample[i] == sample[i - 1] {
            runs += 1;
        }
    }
    let run_ratio = runs as f64 / sample.len() as f64;

    // 低熵/高重复 → 大块
    if entropy_ratio < 0.15 || zero_ratio > 0.4 || run_ratio > 0.3 {
        262144 // 256KB
    } else if entropy_ratio < 0.3 || zero_ratio > 0.15 || run_ratio > 0.15 {
        131072 // 128KB
    } else if entropy_ratio < 0.5 {
        65536 // 64KB
    } else {
        16384 // 16KB
    }
}

/// 将压缩结果直接写入容器文件（便捷函数）
/// 支持自适应块大小
pub fn compress_to_container<F, P>(
    data: &[u8],
    path: P,
    block_config: BlockSizeConfig,
    compressor_factory: F,
) -> std::io::Result<()>
where
    F: Fn() -> crate::compressor::PiHAMCCompressor,
    P: AsRef<Path>,
{
    let block_size = match block_config {
        BlockSizeConfig::Fixed(size) => size,
        BlockSizeConfig::Adaptive => estimate_optimal_block_size(data),
    };

    let mut writer = ContainerWriter::new();

    for chunk in data.chunks(block_size) {
        let mut comp = compressor_factory();
        let (_method, block_data, pi_index, orig_size) = comp.compress_block(chunk);
        writer.add_block(&block_data, &pi_index, orig_size);
    }

    writer.write_to(path)
}

/// 将压缩结果写入容器文件（带字典学习）
/// 适用场景：大量小数据块，如数据库记录、结构化日志
pub fn compress_to_container_with_dict<P>(
    data: &[u8],
    path: P,
    block_config: BlockSizeConfig,
) -> std::io::Result<()>
where
    P: AsRef<Path>,
{
    let block_size = match block_config {
        BlockSizeConfig::Fixed(size) => size,
        BlockSizeConfig::Adaptive => estimate_optimal_block_size(data),
    };

    let mut writer = ContainerWriter::with_dictionary(block_config);

    for chunk in data.chunks(block_size) {
        let hash = {
            use sha2::{Sha256, Digest};
            let mut hasher = Sha256::new();
            hasher.update(chunk);
            let h = format!("{:x}", hasher.finalize());
            let mut pi_bytes = [0u8; 12];
            let pi_len = h.len().min(12);
            pi_bytes[..pi_len].copy_from_slice(&h.as_bytes()[..pi_len]);
            pi_bytes
        };
        writer.add_original_block(chunk, &hash, chunk.len());
    }

    // 训练字典并优化
    writer.train_dictionary();
    writer.write_to(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compressor::PiHAMCCompressor;

    #[test]
    fn test_container_roundtrip_text() {
        let path = std::env::temp_dir().join("pihamc_test_container.pihc");
        let text = "圆周率索引与超维压缩的融合创造了全新的压缩算法范式。";

        // 压缩到容器
        {
            let mut comp = PiHAMCCompressor::default();
            let mut writer = ContainerWriter::new();
            let (_method, data, pi, size) = comp.compress_block(text.as_bytes());
            writer.add_block(&data, &pi, size);
            writer.write_to(&path).unwrap();
        }

        // 从容器解压
        {
            let mut reader = ContainerReader::open(&path).unwrap();
            assert_eq!(reader.block_count(), 1);
            let result = reader.decompress_all().unwrap();
            let result_str = String::from_utf8_lossy(&result);
            assert_eq!(result_str, text);
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_container_multi_block() {
        let path = std::env::temp_dir().join("pihamc_test_multi.pihc");
        let data = vec![0xABu8; 1000];

        // 用 256 字节块大小
        {
            let mut writer = ContainerWriter::new();
            for chunk in data.chunks(256) {
                let mut comp = PiHAMCCompressor::default();
                let (_method, block_data, pi, size) = comp.compress_block(chunk);
                writer.add_block(&block_data, &pi, size);
            }
            writer.write_to(&path).unwrap();
        }

        // 验证完整还原
        {
            let mut reader = ContainerReader::open(&path).unwrap();
            let result = reader.decompress_all().unwrap();
            assert_eq!(result, data);
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_container_large_random() {
        use std::time::{SystemTime, UNIX_EPOCH};
        let path = std::env::temp_dir().join("pihamc_test_random.pihc");
        // 用系统时间种子生成确定性随机数，避免依赖 rand crate
        let seed = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let mut rng = seed;
        let data: Vec<u8> = (0..10000).map(|_| { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (rng >> 33) as u8 }).collect();
        let orig_len = data.len();

        // 写入
        {
            let mut writer = ContainerWriter::new();
            for chunk in data.chunks(4096) {
                let mut comp = PiHAMCCompressor::default();
                let (_method, block_data, pi, size) = comp.compress_block(chunk);
                writer.add_block(&block_data, &pi, size);
            }
            writer.write_to(&path).unwrap();
        }

        // 验证
        {
            let mut reader = ContainerReader::open(&path).unwrap();
            let result = reader.decompress_all().unwrap();
            assert_eq!(result.len(), orig_len);
            assert_eq!(result, data);
        }

        let _ = std::fs::remove_file(&path);
    }
}
