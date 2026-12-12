# Pi-Flash 智能烧录/拷贝工具

> 基于 **Pi-Archive (pihamc)** 多后端自适应流式压缩引擎打造的智能烧录、归档与快速拷贝工具。拷贝数据时自动压缩，写入更快、存得更多，并可随时校验与无损恢复。

一个 Rust 编写的命令行工具，把目录打包成高压缩比的 `.piflash` 镜像，支持完整性校验与还原，适用于 U 盘烧录、设备克隆、数据归档等场景。

## 特性

- **多后端自动择优压缩**：每个数据块在 `Deflate` / `Zstd` / `BWT+Deflate` / `BWT+Zstd` / `Raw` 之间自动选择最优后端。
- **分块流式处理**：大文件按 1MB 分块，逐块独立选择最优后端并做 SHA256 校验，内存占用可控。
- **熵自适应跳过**：已压缩格式（`.zip/.gz/.7z/.mp4/.jpg/.exe/.gguf/.bin` 等）自动直存，不做无效压缩。
- **完整性可验证**：`verify` 逐块解压核对大小，确保镜像无损。
- **四个子命令**：`burn`（压缩烧录）、`restore`（解压恢复）、`verify`（校验）、`clone`（源→目标直拷）。

## 安装 / 构建

需要 Rust 工具链（stable，1.70+）。

```bash
git clone <this-repo-url>
cd piflash
cargo build --release
# 产物: target/release/piflash(.exe)
```

或直接安装到 `~/.cargo/bin`：

```bash
cargo install --path .
```

## 用法

```bash
# 压缩烧录：把目录/文件压缩成 .piflash 镜像
piflash burn  <源路径>  <目标.piflash>

# 解压恢复：从镜像还原到目标目录
piflash restore  <镜像.piflash>  <目标目录>

# 完整性校验
piflash verify  <镜像.piflash>

# 一键克隆（压缩烧录 + 解压恢复）
piflash clone  <源路径>  <目标目录>

# 全局选项
#   -l, --level <1-19>   压缩等级，默认 6（越大越省空间但越慢）
#   -V, --verify         恢复后自动校验
```

示例：

```bash
piflash burn   ./myproject  ./backup.piflash
piflash verify ./backup.piflash
piflash restore ./backup.piflash ./restored
```

## `.piflash` 格式

```
[4B header_len][header(JSON)][数据块...][4B manifest_len][manifest(JSON)]
```

- `header`：魔数 `PIFL`、版本、文件数、原始/压缩总大小、manifest 偏移。
- `manifest`：每个文件的相对路径、原始大小、数据偏移、压缩大小、所选方法、校验索引。

## 关于压缩引擎 pihamc

仓库内 `pihamc/` 目录是随附的压缩引擎 crate（π 索引 + 超维向量 + 流式压缩管线），保证本工具 `cargo build` 即可独立构建，无需外部依赖。详见 `pihamc/`。

## 许可证

MIT，详见 [LICENSE](LICENSE)。
