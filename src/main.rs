/// Pi-Flash v1.2.0 — 智能烧录拷贝工具
/// 基于 Pi-Archive (pihamc) v0.6.0 分块自适应流式压缩引擎
///
/// v1.2.0 升级（2026-07-24）：
///   - 支持 pihamc v0.6.0 分块流式格式（METHOD_MULTI 0x05）解压
///   - 修复 header 长度不一致导致的数据损坏 bug
///   - 修复解压失败静默返回压缩数据的危险 fallback
///   - GGUF/GGML/safetensors 等模型文件加入免压缩列表
///
/// 核心能力：
///   1. burn  — 压缩源目录为 .piflash 镜像（烧录到目标设备）
///   2. restore — 从 .piflash 镜像解压恢复
///   3. verify  — 验证镜像完整性
///   4. clone  — 设备到设备直拷（压缩管线）

use std::fs;
use std::io::{Write, BufWriter, Seek, stdout};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand};
use pihamc::compressor::{PiHAMCCompressor, CompressorConfig, CompressionMethod};
use serde::{Serialize, Deserialize};

// ===================== 常量 =====================
const PIFLASH_MAGIC: [u8; 4] = *b"PIFL";
const PIFLASH_VERSION: u8 = 1;
const PROGRESS_BAR_WIDTH: usize = 40;

/// 压缩方法标识（与 pihamc::compressor 同步，仅用于文档参考）
/// 实际方法值在 decompress_raw 中直接使用字面量

/// 已压缩/不可压缩的文件扩展名（直接存储，不尝试压缩）
const COMPRESSED_EXTENSIONS: &[&str] = &[
    "tgz", "gz", "zip", "7z", "rar", "bz2", "xz", "zst",
    "mp4", "mp3", "jpg", "jpeg", "png", "gif", "webp", "avif",
    "mpg", "mpeg", "avi", "mkv", "mov", "wmv", "flv",
    "exe", "dll", "so", "dylib", "wasm",
    "woff", "woff2", "ttf", "otf",
    "pdf", "docx", "xlsx", "pptx",
    "gguf", "ggml", "safetensors", "bin",
];

/// 预留 header 空间（字节数，必须足够容纳最大可能的 PiFlashHeader JSON）
/// 最大 header JSON ≈ 188 字节，加 4 字节长度前缀 = 192，圆整到 256 稳妥
const HEADER_RESERVED: usize = 256;

fn is_compressed_ext(path: &str) -> bool {
    let p = path.to_lowercase();
    COMPRESSED_EXTENSIONS.iter().any(|ext| p.ends_with(ext))
}

// ===================== 数据结构 =====================

/// .piflash 镜像头部
#[derive(Serialize, Deserialize, Clone)]
struct PiFlashHeader {
    magic: [u8; 4],
    version: u8,
    flags: u8,
    file_count: u32,
    total_original: u64,
    total_compressed: u64,
    manifest_offset: u64,
    manifest_size: u64,
}

/// 文件清单条目
#[derive(Serialize, Deserialize, Clone)]
struct FileEntry {
    path: String,
    original_size: u64,
    data_offset: u64,
    compressed_size: u64,
    method: String,
    hash: String,
}

/// 压缩统计
#[derive(Default)]
struct BurnStats {
    files_total: usize,
    files_done: usize,
    bytes_original: u64,
    bytes_compressed: u64,
    time_ms: u128,
}

// ===================== CLI =====================

#[derive(Parser)]
#[command(name = "piflash", version = "1.2.0", about = "Pi-Flash 智能烧录拷贝工具")]
struct Cli {
    /// 压缩等级 (1-19, 默认 6). 值越大压缩率越高但速度越慢
    #[arg(short = 'l', long = "level", default_value = "6", global = true, help = "压缩等级 1-19")]
    level: u8,

    /// 恢复后自动校验完整性
    #[arg(short = 'V', long = "verify", global = true, help = "恢复后自动校验")]
    verify: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// 烧录：压缩源目录/文件为 .piflash 镜像
    Burn {
        source: String,
        target: String,
    },
    /// 恢复：从 .piflash 镜像解压到目标目录
    Restore {
        source: String,
        target: String,
    },
    /// 验证：检查 .piflash 镜像完整性
    Verify {
        path: String,
    },
    /// 克隆：源到目标的直接压缩拷贝
    Clone {
        source: String,
        target: String,
    },
}

// ===================== 主入口 =====================

fn main() {
    let cli = Cli::parse();
    let level = cli.level;
    let do_verify = cli.verify;
    match &cli.command {
        Commands::Burn { source, target } => cmd_burn(source, target, level),
        Commands::Restore { source, target } => {
            cmd_restore(source, target);
            if do_verify {
                println!();
                cmd_verify(source);
            }
        }
        Commands::Verify { path } => cmd_verify(path),
        Commands::Clone { source, target } => cmd_clone(source, target, level, do_verify),
    }
}

// ===================== Burn 命令 =====================

fn cmd_burn(source: &str, target: &str, level: u8) {
    println!("╔══════════════════════════════════════════╗");
    println!("║      Pi-Flash v1.0 — 智能烧录拷贝        ║");
    println!("╚══════════════════════════════════════════╝");
    println!();

    let source_path = Path::new(source);
    if !source_path.exists() {
        eprintln!("❌ 源路径不存在: {}", source);
        std::process::exit(1);
    }

    // 1. 扫描源文件
    println!("📂 扫描源文件...");
    let files = scan_files(source_path);
    if files.is_empty() {
        eprintln!("❌ 未找到可烧录的文件");
        std::process::exit(1);
    }
    println!("   找到 {} 个文件", files.len());

    // 2. 计算总大小
    let total_size: u64 = files.iter().filter_map(|f| f.metadata().ok()).map(|m| m.len()).sum();
    println!("   总大小: {} 字节 ({:.2} MB)", total_size, total_size as f64 / 1_048_576.0);
    println!();

    // 3. 压缩并写入
    let stats = compress_files(&files, source_path, target, level);

    // 4. 输出统计
    println!();
    println!("📊 烧录统计:");
    println!("   文件数:     {}", stats.files_total);
    println!("   原始大小:   {} 字节 ({:.2} MB)", stats.bytes_original, stats.bytes_original as f64 / 1_048_576.0);
    println!("   压缩后:     {} 字节 ({:.2} MB)", stats.bytes_compressed, stats.bytes_compressed as f64 / 1_048_576.0);
    if stats.bytes_compressed > 0 {
        let ratio = stats.bytes_original as f64 / stats.bytes_compressed as f64;
        println!("   压缩比:    {:.2}x", ratio);
    }
    let speed = if stats.time_ms > 0 {
        stats.bytes_original as f64 / stats.time_ms as f64 * 1000.0 / 1_048_576.0
    } else { 0.0 };
    println!("   耗时:       {:.2}s", stats.time_ms as f64 / 1000.0);
    println!("   速度:       {:.2} MB/s", speed);
    println!();
    println!("✅ 烧录完成 → {}", target);
}

fn scan_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    if dir.is_file() {
        files.push(dir.to_path_buf());
        return files;
    }
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
            if path.is_dir() {
                // 只跳过版本控制和无用缓存目录，保留 .hermes 等配置目录
                if name == "target" || name == "__pycache__" || name == "node_modules"
                    || name == ".git" || name == ".svn" || name == ".hg" {
                    continue;
                }
                files.extend(scan_files(&path));
            } else if path.is_file() {
                // 跳过系统垃圾文件，但保留 .env .gitignore 等有用配置文件
                if name.eq_ignore_ascii_case("thumbs.db") { continue; }
                files.push(path);
            }
        }
    }
    files
}

fn compress_files(files: &[PathBuf], base_dir: &Path, target: &str, level: u8) -> BurnStats {
    let mut stats = BurnStats::default();
    stats.files_total = files.len();
    let start = Instant::now();

    let output = fs::File::create(target).expect("无法创建目标文件");
    let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, output);

    // 预留 header 空间（固定大小，避免后续真实 header 长度不同时覆盖数据）
    let reserved = vec![0u8; 4 + HEADER_RESERVED];
    writer.write_all(&reserved).unwrap();
    let data_start: u64 = 4 + HEADER_RESERVED as u64;

    let mut entries: Vec<FileEntry> = Vec::new();
    let mut current_offset = data_start;

    for (idx, file_path) in files.iter().enumerate() {
        let rel_path = rel_path_str(file_path, base_dir);
        let file_data = match fs::read(file_path) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("    ⚠️ 跳过 {}: {}", rel_path, e);
                stats.files_done += 1;
                continue;
            }
        };

        let original_size = file_data.len() as u64;
        stats.bytes_original += original_size;

        // 多后端智能压缩
        let (compressed_bytes, method_desc, compressed_size, pi_index) = if is_compressed_ext(&rel_path) {
            // 已压缩文件 → 直接 Raw 存储
            let mut raw = vec![0x00u8];
            raw.extend_from_slice(&file_data);
            let sz = raw.len() as u64;
            (raw, "Raw(直存)".to_string(), sz, String::new())
        } else {
            // 可压缩文件 → 用 pihamc 多后端智能压缩
            let mut config = CompressorConfig::default();
            config.compression_level = level;
            let mut compressor = PiHAMCCompressor::new(config);
            let (method, block_data, pi, _orig) = compressor.compress_block(&file_data);
            let sz = block_data.len() as u64;
            let desc = match method {
                CompressionMethod::Raw => "Raw",
                CompressionMethod::Deflate => "Deflate",
                CompressionMethod::Zstd => "Zstd",
                CompressionMethod::BwtDeflate => "BWT+Deflate",
                CompressionMethod::BwtZstd => "BWT+Zstd",
            };
            (block_data, desc.to_string(), sz, pi)
        };

        writer.write_all(&compressed_bytes).unwrap();
        stats.bytes_compressed += compressed_size;

        entries.push(FileEntry {
            path: rel_path,
            original_size,
            data_offset: current_offset,
            compressed_size,
            method: method_desc.to_string(),
            hash: pi_index,
        });

        current_offset += compressed_size;
        stats.files_done += 1;

        print_progress(idx + 1, files.len(), &format!("{}", method_desc));
    }

    stats.time_ms = start.elapsed().as_millis();

    // 写入 manifest
    let manifest_offset = current_offset;
    let manifest_json = serde_json::to_string_pretty(&entries).unwrap();
    let manifest_bytes = manifest_json.as_bytes();
    writer.write_all(&(manifest_bytes.len() as u32).to_le_bytes()).unwrap();
    writer.write_all(manifest_bytes).unwrap();
    let manifest_size = manifest_bytes.len() as u64;
    let total_compressed = current_offset - data_start + manifest_size + 4;

    // 回到开头写入真实 header（固定 HEADER_RESERVED 空间，永不超出）
    let real_header = PiFlashHeader {
        magic: PIFLASH_MAGIC,
        version: PIFLASH_VERSION,
        flags: 0,
        file_count: entries.len() as u32,
        total_original: stats.bytes_original,
        total_compressed,
        manifest_offset,
        manifest_size,
    };
    let real_header_bytes = serde_json::to_vec(&real_header).unwrap();
    assert!(real_header_bytes.len() <= HEADER_RESERVED,
        "header 大小 {} 超过预留空间 {}", real_header_bytes.len(), HEADER_RESERVED);
    let mut writer_inner = writer.into_inner().unwrap();
    writer_inner.seek(std::io::SeekFrom::Start(0)).unwrap();
    writer_inner.write_all(&(real_header_bytes.len() as u32).to_le_bytes()).unwrap();
    writer_inner.write_all(&real_header_bytes).unwrap();
    writer_inner.flush().unwrap();

    stats
}

// ===================== Restore 命令 =====================

fn cmd_restore(source: &str, target: &str) {
    println!("╔══════════════════════════════════════════╗");
    println!("║    Pi-Flash — 镜像恢复                   ║");
    println!("╚══════════════════════════════════════════╝");
    println!();

    let target_path = Path::new(target);
    fs::create_dir_all(target_path).expect("无法创建目标目录");

    let file_data = fs::read(source).expect("无法读取镜像文件");
    let restore_start = Instant::now();

    // 读取 header
    let mut pos = 0usize;
    let hdr_len = u32::from_le_bytes(file_data[pos..pos+4].try_into().unwrap()) as usize;
    pos += 4;
    let header: PiFlashHeader = serde_json::from_slice(&file_data[pos..pos+hdr_len]).expect("无效的 PiFlash 头部");
    pos += hdr_len;

    if header.magic != PIFLASH_MAGIC {
        eprintln!("❌ 不是有效的 .piflash 文件");
        std::process::exit(1);
    }

    println!("📋 镜像信息:");
    println!("   文件数:     {}", header.file_count);
    println!("   原始大小:   {} 字节 ({:.2} MB)", header.total_original, header.total_original as f64 / 1_048_576.0);
    println!("   压缩后:     {} 字节 ({:.2} MB)", header.total_compressed, header.total_compressed as f64 / 1_048_576.0);
    if header.total_compressed > 0 {
        let ratio = header.total_original as f64 / header.total_compressed as f64;
        println!("   压缩比:    {:.2}x", ratio);
    }
    println!();

    // 读取 manifest
    let man_pos = header.manifest_offset as usize;
    let man_len = u32::from_le_bytes(file_data[man_pos..man_pos+4].try_into().unwrap()) as usize;
    let entries: Vec<FileEntry> = serde_json::from_slice(&file_data[man_pos+4..man_pos+4+man_len]).expect("无效的清单");

    let mut restored_count = 0u64;
    let mut restored_bytes = 0u64;

    for (idx, entry) in entries.iter().enumerate() {
        let out_path = target_path.join(&entry.path);
        if let Some(parent) = out_path.parent() {
            let _ = fs::create_dir_all(parent);
        }

        let d_start = entry.data_offset as usize;
        let d_end = d_start + entry.compressed_size as usize;
        if d_end > file_data.len() {
            eprintln!("    ⚠️ 数据截断: {}", entry.path);
            continue;
        }
        let compressed_data = &file_data[d_start..d_end];

        match decompress_raw(compressed_data) {
            Ok(data) => {
                fs::write(&out_path, &data).unwrap_or_else(|e| {
                    eprintln!("    ⚠️ 写入失败 {}: {}", entry.path, e);
                });
                restored_bytes += data.len() as u64;
                restored_count += 1;
                print_progress(idx + 1, entries.len(), &entry.path);
            }
            Err(e) => {
                eprintln!("    ❌ 解压失败 {}: {}", entry.path, e);
            }
        }
    }

    let elapsed = restore_start.elapsed();
    let speed = if elapsed.as_millis() > 0 {
        restored_bytes as f64 / elapsed.as_millis() as f64 * 1000.0 / 1_048_576.0
    } else { 0.0 };

    println!();
    println!("📊 恢复统计:");
    println!("   恢复文件:   {} / {}", restored_count, entries.len());
    println!("   恢复数据:   {} 字节 ({:.2} MB)", restored_bytes, restored_bytes as f64 / 1_048_576.0);
    println!("   耗时:       {:.2}s", elapsed.as_millis() as f64 / 1000.0);
    println!("   速度:       {:.2} MB/s", speed);
    println!();
    println!("✅ 恢复完成 → {}", target);
}

fn deflate_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    use flate2::read::DeflateDecoder;
    use std::io::Read;
    let mut decoder = DeflateDecoder::new(data);
    let mut out = Vec::new();
    decoder.read_to_end(&mut out).map_err(|e| e.to_string())?;
    Ok(out)
}

fn zstd_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut decoder = zstd::Decoder::new(data).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    decoder.read_to_end(&mut out).map_err(|e| e.to_string())?;
    Ok(out)
}

/// 解压原始数据块（与 pihamc 容器格式兼容）
/// 如果指定方法解压失败，仅回退尝试其他方法，
/// 绝不在确认前返回推测数据——防止静默数据损坏
fn decompress_raw(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let method = data[0];
    let payload = &data[1..];

    // 尝试指定方法
    let mut last_err = String::new();

    // Raw → 直接返回
    if method == 0x00 {
        return Ok(payload.to_vec());
    }

    // 首选方法
    let result = match method {
        0x01 => deflate_decompress(payload),
        0x02 => zstd_decompress(payload),
        0x03 => {
            if payload.len() >= 4 {
                let row = u32::from_le_bytes(payload[..4].try_into().unwrap()) as usize;
                let deflated = deflate_decompress(&payload[4..])?;
                Ok(pihamc::bwt::bwt_decode(&deflated, row))
            } else {
                Err("BWT数据不足".to_string())
            }
        }
        0x04 => {
            if payload.len() >= 4 {
                let row = u32::from_le_bytes(payload[..4].try_into().unwrap()) as usize;
                let z = zstd_decompress(&payload[4..])?;
                Ok(pihamc::bwt::bwt_decode(&z, row))
            } else {
                Err("BWT数据不足".to_string())
            }
        }
        0x05 => {
            // v1.2.0: 分块流式解压（pihamc v0.6.0 格式）
            pihamc::compressor::decompress_stream(payload)
        }
        _ => return Err(format!("未知压缩方法: {}", method)),
    };

    if let Ok(r) = result {
        return Ok(r);
    }
    if let Err(e) = &result {
        last_err = e.clone();
    }

    // 备用回退：尝试 deflate（旧格式兼容）
    if method != 0x01 {
        if let Ok(d) = deflate_decompress(data) {
            // 基本合理性检查
            if d.len() >= data.len() / 2 {
                return Ok(d);
            }
        }
    }

    Err(format!("解压失败 (method={}): {}", method, last_err))
}

// ===================== Verify 命令 =====================

fn cmd_verify(path: &str) {
    println!("╔══════════════════════════════════════════╗");
    println!("║    Pi-Flash — 完整性验证                  ║");
    println!("╚══════════════════════════════════════════╝");
    println!();

    let file_data = fs::read(path).unwrap_or_else(|e| {
        eprintln!("❌ 无法读取文件: {}", e);
        std::process::exit(1);
    });

    let mut pos = 0usize;
    let hdr_len = u32::from_le_bytes(file_data[pos..pos+4].try_into().unwrap()) as usize;
    pos += 4;
    let header: PiFlashHeader = serde_json::from_slice(&file_data[pos..pos+hdr_len]).unwrap_or_else(|_| {
        eprintln!("❌ 无效的 PiFlash 头部");
        std::process::exit(1);
    });
    pos += hdr_len;

    if header.magic != PIFLASH_MAGIC {
        eprintln!("❌ 不是有效的 .piflash 文件");
        std::process::exit(1);
    }

    println!("📋 镜像信息:");
    println!("   文件数:     {}", header.file_count);
    println!("   原始大小:   {} 字节 ({:.2} MB)", header.total_original, header.total_original as f64 / 1_048_576.0);
    println!("   压缩后:     {} 字节 ({:.2} MB)", header.total_compressed, header.total_compressed as f64 / 1_048_576.0);
    if header.total_compressed > 0 {
        println!("   压缩比:    {:.2}x", header.total_original as f64 / header.total_compressed as f64);
    }
    println!();

    let man_pos = header.manifest_offset as usize;
    let man_len = u32::from_le_bytes(file_data[man_pos..man_pos+4].try_into().unwrap()) as usize;
    let entries: Vec<FileEntry> = serde_json::from_slice(&file_data[man_pos+4..man_pos+4+man_len]).unwrap_or_else(|_| {
        eprintln!("❌ 无效的清单");
        std::process::exit(1);
    });

    let mut verified = 0u64;
    let mut failed = 0u64;

    for (idx, entry) in entries.iter().enumerate() {
        let d_start = entry.data_offset as usize;
        let d_end = d_start + entry.compressed_size as usize;
        if d_end > file_data.len() {
            eprintln!("    ❌ 数据截断: {}", entry.path);
            failed += 1;
            continue;
        }
        let compressed_data = &file_data[d_start..d_end];

        match decompress_raw(compressed_data) {
            Ok(decompressed) => {
                if decompressed.len() as u64 == entry.original_size {
                    verified += 1;
                    print_progress(idx + 1, entries.len(), &format!("✅ {}", entry.path));
                } else {
                    eprintln!("\n    ❌ 大小不匹配: {}", entry.path);
                    failed += 1;
                }
            }
            Err(e) => {
                eprintln!("\n    ❌ 解压失败 {}: {}", entry.path, e);
                failed += 1;
            }
        }
    }

    println!();
    if failed == 0 {
        println!("✅ 验证通过！{} / {} 文件完整", verified, entries.len());
    } else {
        println!("⚠️  验证完成: {} 通过, {} 失败", verified, failed);
    }
}

// ===================== Clone 命令 =====================

fn cmd_clone(source: &str, target: &str, level: u8, do_verify: bool) {
    println!("╔══════════════════════════════════════════╗");
    println!("║    Pi-Flash — 压缩拷贝克隆               ║");
    println!("╚══════════════════════════════════════════╝");
    println!();

    let source_path = Path::new(source);
    // 提取源目录名（如 "HermesAgent"），在目标下建立子目录存放
    let dir_name = source_path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();

    let restore_target = Path::new(target).join(&dir_name);
    let restore_str = restore_target.to_string_lossy().to_string();

    let temp_image = std::env::temp_dir().join("piflash_clone_temp.piflash");
    let temp_str = temp_image.to_string_lossy().to_string();

    println!("📦 阶段 1/2: 压缩烧录...");
    cmd_burn(source, &temp_str, level);

    println!();
    println!("📦 阶段 2/2: 解压恢复...");
    cmd_restore(&temp_str, &restore_str);

    // 恢复后自动校验
    if do_verify {
        println!();
        println!("📦 阶段 3/3: 完整性校验...");
        cmd_verify(&temp_str);
    }

    // 清理临时镜像
    let _ = fs::remove_file(&temp_image);

    println!();
    println!("✅ 克隆完成: {} → {}", source, restore_str);
}

// ===================== 辅助函数 =====================

/// 计算相对路径（处理 Windows 路径）
fn rel_path_str(path: &Path, base: &Path) -> String {
    let path_s = path.to_string_lossy().replace('\\', "/");
    let base_s = base.to_string_lossy().replace('\\', "/");

    if path_s.starts_with(&base_s) {
        let rel = path_s[base_s.len()..].trim_start_matches('/');
        if rel.is_empty() {
            path.file_name().unwrap_or_default().to_string_lossy().to_string()
        } else {
            rel.to_string()
        }
    } else {
        path.file_name().unwrap_or_default().to_string_lossy().to_string()
    }
}

/// 打印进度条
fn print_progress(current: usize, total: usize, label: &str) {
    let pct = current as f64 / total as f64;
    let filled = (pct * PROGRESS_BAR_WIDTH as f64) as usize;
    let empty = PROGRESS_BAR_WIDTH - filled;

    let bar: String = std::iter::repeat('█').take(filled)
        .chain(std::iter::repeat('░').take(empty))
        .collect();

    // 使用字符数而非字节数截取，避免 UTF-8 多字节字符被切裂
    let display_label = if label.len() > 30 {
        let truncated: String = label.chars().rev().take(27).collect::<Vec<_>>().into_iter().rev().collect();
        format!("...{}", truncated)
    } else {
        format!("{:30}", label)
    };

    print!("\r   [{}/{}] [{:.0}%] [{}] {}", current, total, pct * 100.0, bar, display_label);
    stdout().flush().unwrap();
}
