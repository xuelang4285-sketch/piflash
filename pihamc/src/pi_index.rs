/// π索引系统
/// 将内容哈希映射到圆周率位数上的唯一索引

pub struct PiIndex {
    digits: String,
    index_length: usize,
}

impl PiIndex {
    /// π的前2000位（用于索引生成）
    pub const PI_DIGITS: &'static str = "1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679821480865132823066470938446095505822317253594081284811174502841027019385211055596446229489549303819644288109756659334461284756482337867831652712019091456485669234603486104543266482133936072602491412737245870066063155881748815209209628292540917153643678925903600113305305488204665213841469519415116094330572703657595919530921861173819326117931051185480744623799627495673518857527248912279381830119491298336733624406566430860213949463952247371907021798609437027705392171762931767523846748184676694051320005681271452635608277857713427577896091736371787214684409012249534301465495853710507922796892589235420199561121290219608640344181598136297747713099605187072113499999983729780499510597317328160963185950244594553469083026425223082533446850352619311881710100031378387528865875332083814206171776691473035982534904287554687311595628638823537875937519577818577805321712268066130019278766111959092164201989";

    pub fn new(index_length: usize) -> Self {
        Self {
            digits: Self::PI_DIGITS.to_string(),
            index_length,
        }
    }

    /// 使用默认索引长度(12)
    pub fn default() -> Self {
        Self::new(12)
    }

    /// 将SHA256哈希映射到π位置
    pub fn hash_to_position(&self, hash: &str, offset: u64) -> u64 {
        let part1 = u64::from_str_radix(&hash[0..8], 16).unwrap_or(0);
        let part2 = u64::from_str_radix(&hash[8..16], 16).unwrap_or(0);
        let combined = part1 ^ part2;
        let max_start = self.digits.len().saturating_sub(self.index_length) as u64;
        if max_start == 0 {
            return 0;
        }
        (offset.wrapping_add(combined)) % max_start
    }

    /// 从π位置生成索引字符串
    pub fn generate_index(&self, position: u64) -> String {
        let pos = position as usize;
        if pos + self.index_length > self.digits.len() {
            // 回绕到开头
            let end = self.digits.len() - pos;
            let mut idx = self.digits[pos..].to_string();
            idx.push_str(&self.digits[..self.index_length - end]);
            return idx;
        }
        self.digits[pos..pos + self.index_length].to_string()
    }

    /// 验证π索引是否匹配
    pub fn verify(&self, hash: &str, index: &str, offset: u64) -> bool {
        let pos = self.hash_to_position(hash, offset);
        self.generate_index(pos) == index
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pi_index_generation() {
        let pi = PiIndex::default();
        let idx = pi.generate_index(0);
        assert_eq!(idx.len(), 12);
        assert_eq!(&idx, "141592653589");
    }

    #[test]
    fn test_hash_to_position() {
        let pi = PiIndex::default();
        let hash = "abcdef1234567890abcdef1234567890abcdef1234567890abcdef1234567890";
        let pos = pi.hash_to_position(hash, 0);
        assert!(pos < pi.digits.len() as u64);
    }

    #[test]
    fn test_verify() {
        let pi = PiIndex::default();
        let hash = "a1b2c3d4e5f67890a1b2c3d4e5f67890a1b2c3d4e5f67890a1b2c3d4e5f67890";
        let idx = pi.generate_index(pi.hash_to_position(hash, 0));
        assert!(pi.verify(hash, &idx, 0));
        assert!(!pi.verify(hash, &idx, 1));
    }
}
