/// 超维向量引擎
/// 生成确定性伪随机向量并进行操作

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sha2::{Sha256, Digest};

/// 超维向量
#[derive(Clone, Debug)]
pub struct HyperVector {
    pub data: Vec<f32>,
    pub dimension: usize,
}

impl HyperVector {
    /// 从文本生成确定性向量
    pub fn from_text(text: &str, dimension: usize) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(text.as_bytes());
        let hash = hasher.finalize();
        let seed = u64::from_le_bytes(hash[..8].try_into().unwrap_or([0u8; 8]));

        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut data: Vec<f32> = (0..dimension)
            .map(|_| rng.gen::<f32>() * 2.0 - 1.0)
            .collect();

        // 归一化
        let norm: f32 = data.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in data.iter_mut() {
                *v /= norm;
            }
        }

        Self { data, dimension }
    }

    /// 计算余弦相似度
    pub fn cosine_similarity(&self, other: &HyperVector) -> f32 {
        if self.dimension != other.dimension {
            return 0.0;
        }
        let dot: f32 = self.data.iter().zip(&other.data).map(|(a, b)| a * b).sum();
        let n1: f32 = self.data.iter().map(|v| v * v).sum::<f32>().sqrt();
        let n2: f32 = other.data.iter().map(|v| v * v).sum::<f32>().sqrt();
        if n1 == 0.0 || n2 == 0.0 { 0.0 } else { dot / (n1 * n2) }
    }

    /// 捆绑（叠加）多个向量
    pub fn bundle(vectors: &[&HyperVector]) -> Self {
        if vectors.is_empty() {
            return Self { data: vec![], dimension: 0 };
        }
        let dim = vectors[0].dimension;
        let mut data = vec![0.0f32; dim];
        for v in vectors {
            for (i, val) in v.data.iter().enumerate() {
                data[i] += val;
            }
        }
        let norm: f32 = data.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in data.iter_mut() {
                *v /= norm;
            }
        }
        Self { data, dimension: dim }
    }

    /// 二值化（1位/维度，大幅压缩存储）
    pub fn binarize(&self) -> Vec<u8> {
        let byte_count = (self.dimension + 7) / 8;
        let mut binary = vec![0u8; byte_count];
        for (i, &val) in self.data.iter().enumerate() {
            if val > 0.0 {
                let byte_idx = i / 8;
                let bit_idx = i % 8;
                binary[byte_idx] |= 1 << bit_idx;
            }
        }
        binary
    }

    /// 从二值化数据恢复向量（近似）
    pub fn from_binarized(binary: &[u8], dimension: usize) -> Self {
        let mut data = vec![0.0f32; dimension];
        for i in 0..dimension {
            let byte_idx = i / 8;
            let bit_idx = i % 8;
            data[i] = if byte_idx < binary.len() && (binary[byte_idx] & (1 << bit_idx)) != 0 {
                1.0 / (dimension as f32).sqrt()
            } else {
                -1.0 / (dimension as f32).sqrt()
            };
        }
        Self { data, dimension }
    }

    /// 向量哈希（用于索引）
    pub fn vector_hash(&self) -> String {
        let mut hasher = Sha256::new();
        for &v in &self.data {
            // 格式化为固定精度以确保确定性
            let s = format!("{:.3}", v);
            hasher.update(s.as_bytes());
        }
        format!("{:x}", hasher.finalize())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deterministic_vector() {
        let v1 = HyperVector::from_text("你好世界", 500);
        let v2 = HyperVector::from_text("你好世界", 500);
        assert!((v1.cosine_similarity(&v2) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_different_text_different_vector() {
        let v1 = HyperVector::from_text("苹果", 500);
        let v2 = HyperVector::from_text("香蕉", 500);
        assert!(v1.cosine_similarity(&v2) < 0.8);
    }

    #[test]
    fn test_binarize_roundtrip() {
        let v1 = HyperVector::from_text("测试向量", 100);
        let binary = v1.binarize();
        let v2 = HyperVector::from_binarized(&binary, 100);
        let sim = v1.cosine_similarity(&v2);
        assert!(sim > 0.5);
    }
}
