/// Pi-HAMC 压缩算法库
///
/// 核心模块：
/// - `pi_index` — π索引系统（哈希→圆周率位数映射）
/// - `vector` — 超维向量引擎（确定性向量生成/运算）
/// - `compressor` — 压缩/解压管线（整合zlib可逆载荷）
/// - `streaming` — 流式分块处理（大文件/视频）
/// - `anchor` — 锚点记忆系统（隐私编码+语义搜索）

pub mod pi_index;
#[cfg(feature = "vectors")]
pub mod vector;
pub mod compressor;
pub mod streaming;
pub mod container;
pub mod bwt;
#[cfg(feature = "vectors")]
pub mod anchor;

// 重新导出核心类型
pub use compressor::{PiHAMCCompressor, CompressorConfig, CompressResult, DecompressResult};
pub use streaming::StreamProcessor;
#[cfg(feature = "vectors")]
pub use anchor::AnchorSystem;
#[cfg(feature = "vectors")]
pub use vector::HyperVector;
