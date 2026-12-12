/// 锚点记忆系统
/// 从PAC算法移植：用户锚点 + 相对向量编码

use crate::vector::HyperVector;

/// 锚点记忆条目
#[derive(Clone)]
pub struct AnchorMemory {
    pub content: String,
    pub pi_position: u64,
    pub relative_vector: Vec<f32>,
    pub metadata: AnchorMetadata,
}

/// 锚点元数据
#[derive(Clone)]
pub struct AnchorMetadata {
    pub original_size: usize,
    pub access_count: u64,
    pub last_accessed: u64,
    pub stored_at: u64,
}

/// 锚点记忆系统
pub struct AnchorSystem {
    anchor_seed: String,
    anchor_vector: Option<HyperVector>,
    memories: Vec<AnchorMemory>,
    dimension: usize,
}

impl AnchorSystem {
    pub fn new(dimension: usize) -> Self {
        Self {
            anchor_seed: String::new(),
            anchor_vector: None,
            memories: Vec::new(),
            dimension,
        }
    }

    /// 从种子初始化用户锚点
    pub fn init_anchor(&mut self, seed: &str) {
        self.anchor_seed = seed.to_string();
        self.anchor_vector = Some(HyperVector::from_text(seed, self.dimension));
    }

    /// 存储记忆（相对于锚点编码）
    pub fn store(&mut self, content: &str, pi_position: u64) -> Option<&AnchorMemory> {
        let anchor = self.anchor_vector.as_ref()?;
        let content_vector = HyperVector::from_text(content, self.dimension);

        // 计算相对向量 (content - anchor)
        let relative: Vec<f32> = content_vector.data.iter()
            .zip(&anchor.data)
            .map(|(c, a)| c - a)
            .collect();

        let memory = AnchorMemory {
            content: content.to_string(),
            pi_position,
            relative_vector: relative,
            metadata: AnchorMetadata {
                original_size: content.len(),
                access_count: 0,
                last_accessed: current_time(),
                stored_at: current_time(),
            },
        };

        self.memories.push(memory);
        self.memories.last()
    }

    /// 搜索相似记忆
    pub fn search(&self, query: &str, threshold: f32, limit: usize) -> Vec<SimilarResult> {
        let Some(anchor) = &self.anchor_vector else { return vec![] };
        let query_vector = HyperVector::from_text(query, self.dimension);

        // 搜索时：将查询向量+锚点向量与存储的记忆向量对比
        let mut results: Vec<SimilarResult> = self.memories.iter()
            .map(|m| {
                // 重构内容向量 = 锚点 + 相对向量
                let content_vec: Vec<f32> = anchor.data.iter()
                    .zip(&m.relative_vector)
                    .map(|(a, r)| a + r)
                    .collect();
                let reconstructed = HyperVector {
                    data: content_vec,
                    dimension: self.dimension,
                };
                let similarity = query_vector.cosine_similarity(&reconstructed);
                SimilarResult {
                    content: m.content.clone(),
                    pi_position: m.pi_position,
                    similarity,
                }
            })
            .filter(|r| r.similarity >= threshold)
            .collect();

        results.sort_by(|a, b| b.similarity.partial_cmp(&a.similarity).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(limit);
        results
    }

    /// 链式回忆
    pub fn chain_recall(&self, start_pi: u64, max_depth: usize) -> Vec<ChainItem> {
        let mut chain = Vec::new();
        let start_idx = self.memories.iter().position(|m| m.pi_position == start_pi);

        if let Some(idx) = start_idx {
            let mut current = idx;
            for depth in 0..max_depth {
                if current >= self.memories.len() { break; }
                let m = &self.memories[current];
                chain.push(ChainItem {
                    content: m.content.clone(),
                    pi_position: m.pi_position,
                    depth,
                });
                // 模拟链式跳转：找最相似的下一项
                if let Some(next) = self.find_next_in_chain(current) {
                    current = next;
                } else {
                    break;
                }
            }
        }
        chain
    }

    fn find_next_in_chain(&self, current_idx: usize) -> Option<usize> {
        let current = &self.memories[current_idx];
        let current_vec: Vec<f32> = if let Some(anchor) = &self.anchor_vector {
            anchor.data.iter()
                .zip(&current.relative_vector)
                .map(|(a, r)| a + r)
                .collect()
        } else {
            return None;
        };

        self.memories.iter()
            .enumerate()
            .filter(|(i, _)| *i != current_idx)
            .map(|(i, m)| {
                let m_vec: Vec<f32> = if let Some(anchor) = &self.anchor_vector {
                    anchor.data.iter()
                        .zip(&m.relative_vector)
                        .map(|(a, r)| a + r)
                        .collect()
                } else {
                    return (i, 0.0f32);
                };
                let sim = cosine_sim(&current_vec, &m_vec);
                (i, sim)
            })
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .filter(|(_, sim)| *sim > 0.3)
            .map(|(i, _)| i)
    }

    pub fn memory_count(&self) -> usize {
        self.memories.len()
    }

    pub fn has_anchor(&self) -> bool {
        self.anchor_vector.is_some()
    }
}

#[derive(Clone)]
pub struct SimilarResult {
    pub content: String,
    pub pi_position: u64,
    pub similarity: f32,
}

#[derive(Clone)]
pub struct ChainItem {
    pub content: String,
    pub pi_position: u64,
    pub depth: usize,
}

fn current_time() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() { return 0.0; }
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let n1: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let n2: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n1 == 0.0 || n2 == 0.0 { 0.0 } else { dot / (n1 * n2) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_anchor_init() {
        let mut sys = AnchorSystem::new(256);
        sys.init_anchor("夏夜的萤火虫、外婆的故事、雨后泥土的清香");
        assert!(sys.has_anchor());
    }

    #[test]
    fn test_store_and_search() {
        let mut sys = AnchorSystem::new(256);
        sys.init_anchor("童年的夏日记忆");

        sys.store("人工智能是未来的核心技术", 100);
        sys.store("机器学习从数据中发现模式", 200);
        sys.store("今天天气很好适合出门散步", 300);

        let results = sys.search("AI技术", 0.1, 5);
        assert!(results.len() >= 1);
        assert!(results[0].similarity > 0.0);
    }
}
