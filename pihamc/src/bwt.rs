/// Burrows-Wheeler Transform (BWT) 预处理
///
/// 无损可逆变换，将输入重排为"相同字符聚集"的形式，
/// 显著提升后续压缩算法的效果（尤其对文本和结构化数据）。
///
/// 算法原理：
/// 1. 构建所有循环移位
/// 2. 按字典序排序
/// 3. 取最后一列作为输出 + 原始行索引

/// 执行 BWT 变换（倍增后缀数组 + 加倍字符串，O(n log n)）
/// 返回 (变换后数据, 原始行索引)
pub fn bwt_encode(data: &[u8]) -> (Vec<u8>, usize) {
    if data.is_empty() {
        return (Vec::new(), 0);
    }
    if data.len() == 1 {
        return (data.to_vec(), 0);
    }

    let n = data.len();
    if n <= 8192 {
        // 小数据用朴素排序
        let mut indices: Vec<usize> = (0..n).collect();
        indices.sort_by(|&a, &b| {
            for k in 0..n {
                let ca = data[(a + k) % n];
                let cb = data[(b + k) % n];
                if ca != cb {
                    return ca.cmp(&cb);
                }
            }
            std::cmp::Ordering::Equal
        });
        let original_row = indices.iter().position(|&i| i == 0).unwrap_or(0);
        let result: Vec<u8> = indices.iter().map(|&i| data[(i + n - 1) % n]).collect();
        return (result, original_row);
    }

    // 大数据：在加倍字符串上用倍增法构造后缀数组
    // 比较 S[i..] 和 S[j..] 等价于比较 S+S 中从 i,j 开始的子串
    let m = 2 * n;
    // 拼接加倍字符串
    let doubled: Vec<u8> = data.iter().cloned().chain(data.iter().cloned()).collect();

    // 倍增后缀数组
    let mut sa: Vec<usize> = (0..m).collect();
    let mut rank: Vec<u32> = doubled.iter().map(|&b| b as u32).collect();
    let mut tmp = vec![0u32; m];
    let mut k: usize = 1;

    while k < m {
        sa.sort_by_key(|&i| {
            let r1 = rank[i];
            let r2 = if i + k < m { rank[i + k] } else { 0 };
            (r1, r2)
        });

        tmp[sa[0]] = 0;
        for i in 1..m {
            let prev = (rank[sa[i - 1]], if sa[i - 1] + k < m { rank[sa[i - 1] + k] } else { 0 });
            let curr = (rank[sa[i]], if sa[i] + k < m { rank[sa[i] + k] } else { 0 });
            tmp[sa[i]] = tmp[sa[i - 1]] + if curr > prev { 1 } else { 0 };
        }
        rank.copy_from_slice(&tmp);
        if rank[sa[m - 1]] as usize == m - 1 {
            break;
        }
        k <<= 1;
    }

    // 只取前缀长度 < n 的位置
    let rotations: Vec<usize> = sa.into_iter().filter(|&i| i < n).collect();
    let original_row = rotations.iter().position(|&i| i == 0).unwrap_or(0);

    // 取最后一列
    let result: Vec<u8> = rotations.iter().map(|&i| {
        if i == 0 { data[n - 1] } else { data[i - 1] }
    }).collect();

    (result, original_row)
}

/// 执行逆 BWT 变换
pub fn bwt_decode(data: &[u8], original_row: usize) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }
    if data.len() == 1 {
        return data.to_vec();
    }

    let n = data.len();
    // 第一步：计算每个字符的出现次数和累积和
    let mut count = [0usize; 256];
    for &b in data {
        count[b as usize] += 1;
    }

    // 计算累积和（每个字符在 First 列中的起始位置）
    let mut cum_sum = [0usize; 256];
    let mut total = 0;
    for i in 0..256 {
        cum_sum[i] = total;
        total += count[i];
    }

    // 第二步：构建 Next 数组
    // T[i] 记录 data[i] 是第几次出现（在其字符类别中）
    let mut occurrence = [0usize; 256];
    let mut next = vec![0usize; n];
    for i in 0..n {
        let b = data[i] as usize;
        next[i] = cum_sum[b] + occurrence[b];
        occurrence[b] += 1;
    }

    // 第三步：从 original_row 开始，沿 Next 链重构
    // 先收集 L 列字符，然后反转得到原始串
    let mut result = Vec::with_capacity(n);
    let mut idx = original_row;
    for _ in 0..n {
        result.push(data[idx]);
        idx = next[idx];
    }
    result.reverse();

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bwt_roundtrip_text() {
        let input = "圆周率索引与超维压缩的融合".as_bytes();
        let (encoded, row) = bwt_encode(input);
        let decoded = bwt_decode(&encoded, row);
        assert_eq!(decoded, input);
    }

    #[test]
    fn test_bwt_roundtrip_binary() {
        let input = vec![0xAB, 0xCD, 0xEF, 0x12, 0x34, 0x56, 0x78, 0x90];
        let (encoded, row) = bwt_encode(&input);
        let decoded = bwt_decode(&encoded, row);
        assert_eq!(decoded, input);
    }

    #[test]
    fn test_bwt_repeated() {
        let input = b"AAAAAAAABBBBBBBBCCCCCCCC";
        let (encoded, row) = bwt_encode(input);
        // BWT 应该让相同字符聚集
        let decoded = bwt_decode(&encoded, row);
        assert_eq!(decoded, input);
    }

    #[test]
    fn test_bwt_empty() {
        assert_eq!(bwt_encode(b""), (Vec::new(), 0));
        assert_eq!(bwt_decode(b"", 0), Vec::<u8>::new());
    }

    #[test]
    fn test_bwt_single_byte() {
        assert_eq!(bwt_encode(b"A"), (vec![b'A'], 0));
        assert_eq!(bwt_decode(b"A", 0), vec![b'A']);
    }

    #[test]
    fn test_bwt_large_data() {
        // JSON-like data to test BWT on structured content
        let mut data = Vec::new();
        for i in 0..500 {
            data.extend_from_slice(format!(r#"{{"id":{},"name":"user_{}","data":"{}"}},"#,
                i, i, "x".repeat(20)).as_bytes());
        }
        let (encoded, row) = bwt_encode(&data);
        let decoded = bwt_decode(&encoded, row);
        assert_eq!(decoded, data, "BWT large data roundtrip failed ({} bytes)", data.len());
    }

    #[test]
    fn test_bwt_real_json() {
        let mut data = Vec::new();
        for i in 0..2000 {
            data.extend_from_slice(format!(
                r#"{{"id":{},"user":"user_{}","tags":["a","b","c"],"score":{}}}"#,
                i, i, i % 100
            ).as_bytes());
        }
        let (encoded, row) = bwt_encode(&data);
        let decoded = bwt_decode(&encoded, row);
        assert_eq!(decoded, data, "BWT JSON roundtrip failed ({} bytes)", data.len());
    }
}
