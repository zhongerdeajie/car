"""
车牌识别语言模型后处理模块
基于字符级 n-gram 语言模型 + 规则约束的车牌纠错引擎

核心能力：
1. 字符级 4-gram 语言模型重打分
2. 车牌语法规则校验（省份简称、新能源格式等）
3. 候选序列束搜索重排
4. 相似字符混淆修正（0/O, 1/I, 2/Z 等）
"""

import re
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict


# ==================== 字符混淆映射 ====================
# 视觉上容易混淆的字符对及其互相转换概率
CONFUSION_PAIRS = {
    '0': 'OD', 'O': '0D', 'D': '0O',   # 0 vs O vs D
    '1': 'IL', 'I': '1L', 'L': '1I',   # 1 vs I vs L
    '2': 'Z', 'Z': '2',                # 2 vs Z
    '5': 'S', 'S': '5',                # 5 vs S
    '6': 'G', 'G': '6',                # 6 vs G
    '8': 'B', 'B': '8',                # 8 vs B
    '9': 'q',                           # 9 偶尔被误判
}

# 构建双向混淆表
CHAR_CONFUSION: Dict[str, List[str]] = {}
for k, vs in CONFUSION_PAIRS.items():
    if k not in CHAR_CONFUSION:
        CHAR_CONFUSION[k] = []
    for v in vs:
        if v not in CHAR_CONFUSION[k]:
            CHAR_CONFUSION[k].append(v)


# ==================== 车牌语法规则 ====================
PROVINCE_CHARS = set("京沪粤渝冀鲁豫云辽黑湘皖闽赣苏浙川鄂桂陕甘青宁新蒙藏吉贵晋琼津")
SPECIAL_CHARS = set("警学挂使领试超")
HONG_KONG_MACAU = set("港澳")
NEW_ENERGY_LETTERS = set("ABCDEF")
ALPHANUMERIC = set("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789")


class PlateSyntaxValidator:
    """车牌语法规则校验器"""
    
    @staticmethod
    def validate(plate: str) -> Tuple[bool, str, float]:
        """
        校验车牌是否符合语法规则
        
        Returns:
            (is_valid, error_msg, confidence_score)
        """
        if not plate or len(plate) < 6:
            return False, "车牌长度过短", 0.0
        
        first = plate[0]
        
        # 省份简称 → 普通车
        if first in PROVINCE_CHARS:
            if len(plate) >= 8 and len(plate) > 1 and plate[1] in NEW_ENERGY_LETTERS:
                # 新能源车牌：省份 + 字母(A-F) + 6位字母数字 + 检验位
                if len(plate) >= 8:
                    rest = plate[2:]
                    if all(c in ALPHANUMERIC for c in rest):
                        return True, "", 0.95
                    else:
                        return False, f"新能源车牌格式错误: '{rest}'", 0.5
                return False, "新能源车牌长度不足", 0.3
            else:
                # 普通车牌：省份 + 字母 + 5位字母数字
                if len(plate) >= 7:
                    rest = plate[1:]
                    if all(c in ALPHANUMERIC for c in rest):
                        return True, "", 0.9
                    else:
                        return False, f"普通车牌格式错误: '{rest}'", 0.5
                return False, "普通车牌长度不足", 0.3
        
        # 特殊车辆
        elif first in SPECIAL_CHARS:
            if len(plate) >= 6:
                rest = plate[1:]
                if all(c in ALPHANUMERIC for c in rest):
                    return True, "", 0.85
                return False, f"特殊车牌格式错误", 0.4
            return False, "特殊车牌长度不足", 0.3
        
        # 港澳出入境
        elif first in HONG_KONG_MACAU:
            if len(plate) >= 6:
                return True, "", 0.8
            return False, "出入境车牌长度不足", 0.3
        
        return False, f"首字符'{first}'不是有效的车牌前缀", 0.1


@dataclass
class LMConfig:
    """语言模型配置"""
    ngram_order: int = 4           # n-gram 阶数
    smoothing: float = 0.01        # Laplace 平滑系数
    rule_weight: float = 2.0       # 规则匹配的权重倍增
    confusion_penalty: float = 0.5  # 混淆字符惩罚系数
    beam_width: int = 5            # 束搜索宽度


class CharacterLanguageModel:
    """
    字符级 n-gram 语言模型
    
    训练方式：从大量车牌数据中统计字符序列的联合概率
    使用 Add-k 平滑处理未登录词
    """
    
    def __init__(self, config: Optional[LMConfig] = None):
        self.config = config or LMConfig()
        self.ngram_counts: Dict[Tuple[str, ...], int] = defaultdict(int)
        self.context_counts: Dict[Tuple[str, ...], int] = defaultdict(int)
        self.vocab_size: int = 0
        self.total_ngrams: int = 0
        self._trained = False
    
    def train(self, plates: List[str]) -> None:
        """
        从车牌列表训练 n-gram 语言模型
        
        Args:
            plates: 车牌字符串列表，如 ["皖A12345", "粤BABCDE", ...]
        """
        # 添加起始和结束标记
        START = '<S>'
        END = '</S>'
        k = self.config.smoothing
        
        for plate in plates:
            chars = [START] + list(plate) + [END]
            
            for n in range(1, self.config.ngram_order + 1):
                for i in range(len(chars) - n + 1):
                    ngram = tuple(chars[i:i + n])
                    self.ngram_counts[ngram] += 1
                    self.total_ngrams += 1
                    
                    # 记录上下文计数（用于条件概率）
                    if len(ngram) > 1:
                        context = ngram[:-1]
                        self.context_counts[context] += 1
        
        self.vocab_size = len(set(
            c for ngram in self.ngram_counts for c in ngram
        ))
        self._trained = True
    
    def score(self, plate: str) -> float:
        """
        计算车牌字符串的 log 概率得分
        
        Returns:
            对数概率（越高越好）
        """
        if not self._trained:
            return 0.0
        
        START = '<S>'
        END = '</S>'
        k = self.config.smoothing
        log_prob = 0.0
        chars = [START] + list(plate) + [END]
        
        for n in range(2, min(self.config.ngram_order + 1, len(chars) + 1)):
            for i in range(len(chars) - n + 1):
                ngram = tuple(chars[i:i + n])
                context = ngram[:-1]
                
                # Add-k 平滑
                count = self.ngram_counts.get(ngram, 0) + k
                context_count = self.context_counts.get(context, 0) + k * self.vocab_size
                
                log_prob += math.log(count / context_count)
        
        return log_prob
    
    def get_ngram_prob(self, char: str, context: Tuple[str, ...]) -> float:
        """获取给定上下文下下一个字符的条件概率"""
        if not self._trained:
            return 1.0 / 75  # 均匀分布
        
        k = self.config.smoothing
        ngram = context + (char,)
        
        count = self.ngram_counts.get(ngram, 0) + k
        context_count = self.context_counts.get(context, 0) + k * self.vocab_size
        
        return count / context_count


class PlatePostProcessor:
    """
    车牌识别后处理器
    
    集成语言模型 + 规则校验 + 混淆字符修正
    """
    
    def __init__(self, lm_config: Optional[LMConfig] = None):
        self.config = lm_config or LMConfig()
        self.lm = CharacterLanguageModel(self.config)
        self.validator = PlateSyntaxValidator()
        self._lm_trained = False
    
    def train_language_model(self, plates: List[str]) -> None:
        """训练语言模型"""
        self.lm.train(plates)
        self._lm_trained = True
    
    def correct(self, plate_text: str, char_probs: Optional[np.ndarray] = None) -> Dict:
        """
        对识别结果进行纠错
        
        Args:
            plate_text: 原始识别结果
            char_probs: 每个位置的字符概率分布 (optional)
            
        Returns:
            纠错结果字典
        """
        if not plate_text or plate_text == "未识别":
            return {
                "original": plate_text,
                "corrected": plate_text,
                "confidence": 0.0,
                "corrections": [],
                "syntax_valid": False,
                "syntax_msg": "",
            }
        
        # Step 1: 语法规则校验
        is_valid, syntax_msg, syntax_conf = self.validator.validate(plate_text)
        
        # Step 2: 语言模型打分
        lm_score = self.lm.score(plate_text) if self._lm_trained else 0.0
        
        # Step 3: 混淆字符修正
        corrected, corrections = self._fix_confusion_chars(plate_text, char_probs)
        
        # Step 4: 语法修正
        syntax_corrected, syntax_corrections = self._fix_syntax_errors(corrected)
        
        # Step 5: 束搜索优化（如果提供了逐字符概率）
        final_result = corrected
        if char_probs is not None and self._lm_trained:
            final_result = self._beam_search_decode(char_probs)
        
        # 最终语法验证
        final_valid, final_msg, final_conf = self.validator.validate(final_result)
        
        all_corrections = corrections + syntax_corrections
        
        # 综合置信度
        confidence = self._compute_confidence(
            lm_score, final_conf, final_valid, char_probs
        )
        
        return {
            "original": plate_text,
            "corrected": final_result,
            "confidence": round(confidence, 4),
            "corrections": all_corrections,
            "syntax_valid": final_valid,
            "syntax_msg": final_msg,
            "lm_score": round(lm_score, 4),
        }
    
    def _fix_confusion_chars(
        self, plate: str, char_probs: Optional[np.ndarray] = None
    ) -> Tuple[str, List[Dict]]:
        """修正视觉混淆字符"""
        corrections = []
        result = list(plate)
        
        for i, char in enumerate(result):
            if char in CHAR_CONFUSION:
                candidates = CHAR_CONFUSION[char]
                best_char = char
                best_prob = -1
                
                # 如果有逐字符概率分布，选择概率最高的候选
                if char_probs is not None and i < len(char_probs):
                    for cand in candidates:
                        # 查找候选字符在字符集中的索引
                        cand_idx = self._find_char_index(cand)
                        if cand_idx >= 0 and cand_idx < len(char_probs[i]):
                            prob = char_probs[i][cand_idx]
                            if prob > best_prob:
                                best_prob = prob
                                best_char = cand
                
                if best_char != char:
                    corrections.append({
                        "position": i,
                        "original": char,
                        "corrected": best_char,
                        "type": "confusion",
                    })
                    result[i] = best_char
        
        return ''.join(result), corrections
    
    def _fix_syntax_errors(self, plate: str) -> Tuple[str, List[Dict]]:
        """修正语法错误"""
        corrections = []
        if len(plate) < 1:
            return plate, corrections
        
        first = plate[0]
        result = list(plate)
        
        # 首字符不在合法集合中 → 尝试从混淆字符修正
        if first not in PROVINCE_CHARS and first not in SPECIAL_CHARS and first not in HONG_KONG_MACAU:
            # 尝试从混淆映射中找替代
            if first in CHAR_CONFUSION:
                for alt in CHAR_CONFUSION[first]:
                    if alt in PROVINCE_CHARS or alt in SPECIAL_CHARS or alt in HONG_KONG_MACAU:
                        corrections.append({
                            "position": 0,
                            "original": first,
                            "corrected": alt,
                            "type": "syntax_prefix",
                        })
                        result[0] = alt
                        break
        
        return ''.join(result), corrections
    
    def _beam_search_decode(self, char_probs: np.ndarray) -> str:
        """
        基于语言模型的束搜索解码
        
        Args:
            char_probs: shape (T, vocab_size) 每个时间步的字符概率
            
        Returns:
            最优车牌字符串
        """
        beam_width = self.config.beam_width
        k = self.config.smoothing
        
        # 初始化束：beam = [(序列, log概率)]
        beams = [([], 0.0)]
        
        START = '<S>'
        
        for t in range(len(char_probs)):
            new_beams = []
            
            for seq, seq_score in beams:
                # 获取当前步的 top-k 候选字符
                top_indices = np.argsort(char_probs[t])[-beam_width * 2:]
                
                for idx in top_indices:
                    char_prob = char_probs[t][idx]
                    if char_prob < 1e-6:
                        continue
                    
                    new_seq = seq + [idx]
                    new_score = seq_score + math.log(char_prob + k)
                    
                    # 语言模型加分
                    if self._lm_trained and len(new_seq) >= 2:
                        context = tuple([START] + new_seq[:-1][-3:])
                        char = self._index_to_char(idx)
                        if char:
                            lm_prob = self.lm.get_ngram_prob(char, context)
                            new_score += self.config.rule_weight * math.log(lm_prob + k)
                    
                    new_beams.append((new_seq, new_score))
            
            # 保留 top beam_width
            new_beams.sort(key=lambda x: x[1], reverse=True)
            beams = new_beams[:beam_width]
        
        if not beams:
            return ""
        
        best_seq = beams[0][0]
        return self._decode_indices(best_seq)
    
    def _decode_indices(self, indices: List[int]) -> str:
        """将字符索引解码为车牌字符串"""
        CHARS = '_0123456789ABCDEFGHJKLMNPQRSTUVWXYZ京沪粤渝冀鲁豫云辽黑湘皖闽赣苏浙川鄂桂陕甘青宁新蒙藏吉贵晋琼津警学港澳挂使领试超'
        result = []
        for idx in indices:
            if idx < len(CHARS):
                char = CHARS[idx]
                if char != '_':
                    result.append(char)
        return ''.join(result)
    
    def _index_to_char(self, idx: int) -> Optional[str]:
        """索引转字符"""
        CHARS = '_0123456789ABCDEFGHJKLMNPQRSTUVWXYZ京沪粤渝冀鲁豫云辽黑湘皖闽赣苏浙川鄂桂陕甘青宁新蒙藏吉贵晋琼津警学港澳挂使领试超'
        if idx < len(CHARS):
            return CHARS[idx]
        return None
    
    def _find_char_index(self, char: str) -> int:
        """查找字符在字符集中的索引"""
        CHARS = '_0123456789ABCDEFGHJKLMNPQRSTUVWXYZ京沪粤渝冀鲁豫云辽黑湘皖闽赣苏浙川鄂桂陕甘青宁新蒙藏吉贵晋琼津警学港澳挂使领试超'
        try:
            return CHARS.index(char)
        except ValueError:
            return -1
    
    def _compute_confidence(
        self, lm_score: float, syntax_conf: float,
        syntax_valid: bool, char_probs: Optional[np.ndarray]
    ) -> float:
        """综合计算置信度"""
        # 语法置信度
        base = syntax_conf if syntax_valid else syntax_conf * 0.3
        
        # 逐字符平均概率
        char_conf = 0.0
        if char_probs is not None and len(char_probs) > 0:
            char_conf = float(np.mean(np.max(char_probs, axis=-1)))
        
        # 语言模型归一化得分（log 概率转近似 [0,1]）
        lm_norm = min(1.0, max(0.0, (lm_score + 20) / 20)) if lm_score != 0 else 0.5
        
        # 加权融合
        confidence = (
            base * 0.35 +
            char_conf * 0.35 +
            lm_norm * 0.30
        )
        
        return min(1.0, max(0.0, confidence))


def build_post_processor_from_samples(sample_plates: List[str]) -> PlatePostProcessor:
    """
    从样本车牌列表构建后处理器
    
    Args:
        sample_plates: 已知的正确车牌列表用于训练语言模型
        
    Returns:
        配置好的 PlatePostProcessor 实例
    """
    pp = PlatePostProcessor()
    
    # 生成扩充训练数据（添加合理变体）
    expanded_plates = list(sample_plates)
    for plate in sample_plates:
        # 添加大小写变体
        expanded_plates.append(plate.upper())
        expanded_plates.append(plate.lower())
    
    pp.train_language_model(expanded_plates)
    return pp
