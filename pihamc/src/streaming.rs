/// 流式分块处理
/// 大文件分块压缩/解压，适用于视频/音频流

use std::time::Instant;
use crate::compressor::{PiHAMCCompressor, CompressorConfig};
#[cfg(feature = "vectors")]
use rayon::prelude::*;

/// 分块压缩结果
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct StreamCompressResult {
    pub blocks: Vec<BlockInfo>,
    pub total_original_size: usize,
    pub total_compressed_size: usize,
    pub total_time_ms: u64,
    pub block_count: usize,
    pub compression_ratio: f64,
}

/// 单块信息
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct BlockInfo {
    pub index: usize,
    pub pi_index: String,
    pub original_size: usize,
    pub payload: Option<String>,
    pub time_ms: u64,
}

/// 流式处理器
pub struct StreamProcessor {
    compressor: PiHAMCCompressor,
    block_size: usize,
}

impl StreamProcessor {
    /// 创建流式处理器
    /// block_size: 每块处理的字节数（默认1MB）
    pub fn new(config: CompressorConfig, block_size: usize) -> Self {
        Self {
            compressor: PiHAMCCompressor::new(config),
            block_size,
        }
    }

    /// 创建默认流式处理器（1MB分块）
    pub fn default() -> Self {
        Self::new(CompressorConfig::default(), 1024 * 1024)
    }

    /// 流式压缩（分块处理）
    pub fn compress_stream(&mut self, data: &[u8]) -> StreamCompressResult {
        #[cfg(feature = "vectors")]
        if data.len() > self.block_size * 4 {
            return self.compress_stream_parallel(data);
        }
        self.compress_stream_sequential(data)
    }

    /// 并行流式压缩 (大文件加速)
    #[cfg(feature = "vectors")]
    fn compress_stream_parallel(&self, data: &[u8]) -> StreamCompressResult {
        let start = Instant::now();
        let chunks: Vec<(usize, &[u8])> = data.chunks(self.block_size).enumerate().collect();
        let config = self.compressor.config.clone();

        let block_results: Vec<BlockInfo> = chunks.par_iter().map(|(i, chunk)| {
            let chunk_start = Instant::now();
            let mut local_comp = PiHAMCCompressor::new(config.clone());
            let result = local_comp.compress_raw(chunk);
            BlockInfo {
                index: *i,
                pi_index: result.pi_index,
                original_size: chunk.len(),
                payload: result.payload,
                time_ms: chunk_start.elapsed().as_millis() as u64,
            }
        }).collect();

        let total_original: usize = block_results.iter().map(|b| b.original_size).sum();
        let total_compressed: usize = block_results.iter().map(|b| b.payload.as_ref().map_or(0, |p| p.len())).sum();
        let total_time = start.elapsed().as_millis() as u64;

        StreamCompressResult {
            block_count: block_results.len(),
            blocks: block_results,
            total_original_size: total_original,
            total_compressed_size: total_compressed,
            total_time_ms: total_time,
            compression_ratio: if total_compressed > 0 { total_original as f64 / total_compressed as f64 } else { 1.0 },
        }
    }

    /// 顺序流式压缩
    fn compress_stream_sequential(&mut self, data: &[u8]) -> StreamCompressResult {
        let start = Instant::now();
        let mut blocks = Vec::new();
        let mut total_original = 0usize;
        let mut total_compressed = 0usize;

        for (i, chunk) in data.chunks(self.block_size).enumerate() {
            let chunk_start = Instant::now();

            // 直接压缩原始二进制块
            let result = self.compressor.compress_raw(chunk);

            let block_time = chunk_start.elapsed().as_millis() as u64;

            let block_info = BlockInfo {
                index: i,
                pi_index: result.pi_index.clone(),
                original_size: chunk.len(),
                payload: result.payload.clone(),
                time_ms: block_time,
            };

            total_original += chunk.len();
            total_compressed += result.compressed_size;
            blocks.push(block_info);
        }

        let total_time = start.elapsed().as_millis() as u64;

        StreamCompressResult {
            block_count: blocks.len(),
            blocks,
            total_original_size: total_original,
            total_compressed_size: total_compressed,
            total_time_ms: total_time,
            compression_ratio: if total_compressed > 0 {
                total_original as f64 / total_compressed as f64
            } else {
                1.0
            },
        }
    }

    /// 流式解压
    pub fn decompress_stream(&self, blocks: &[BlockInfo]) -> Vec<u8> {
        let mut result = Vec::new();

        for block in blocks {
            if let Some(ref payload) = block.payload {
                let decompressed = self.compressor.decompress(&block.pi_index, Some(payload.as_str()));
                if let Some(ref raw) = decompressed.raw_bytes {
                    result.extend_from_slice(raw);
                } else if let Some(ref text) = decompressed.text {
                    // 回退：旧格式兼容
                    result.extend_from_slice(text.as_bytes());
                }
            }
        }

        result
    }

    /// 获取内部压缩器引用
    pub fn compressor(&self) -> &PiHAMCCompressor {
        &self.compressor
    }

    /// 获取内部压缩器可变引用
    pub fn compressor_mut(&mut self) -> &mut PiHAMCCompressor {
        &mut self.compressor
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stream_compress_small() {
        let mut processor = StreamProcessor::new(CompressorConfig::default(), 512);
        let input = "这是一段测试数据，用于验证流式压缩功能是否正常工作。";
        let data = input.as_bytes();
        let result = processor.compress_stream(data);
        assert!(result.block_count >= 1);
        assert!(result.total_original_size > 0);

        let decompressed = processor.decompress_stream(&result.blocks);
        assert_eq!(decompressed, data);
    }

    #[test]
    fn test_stream_compress_large() {
        let mut processor = StreamProcessor::new(CompressorConfig::default(), 256);
        let data = vec![0xABu8; 1000];
        let result = processor.compress_stream(&data);
        assert!(result.block_count >= 3);

        let decompressed = processor.decompress_stream(&result.blocks);
        assert_eq!(decompressed.len(), data.len());
        assert_eq!(decompressed, data);
    }

    #[test]
    fn test_stream_with_empty() {
        let mut processor = StreamProcessor::default();
        let result = processor.compress_stream(b"");
        assert_eq!(result.block_count, 0);
        let decompressed = processor.decompress_stream(&result.blocks);
        assert!(decompressed.is_empty());
    }
}
