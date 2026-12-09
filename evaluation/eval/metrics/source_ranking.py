"""Original normalized ranking functions used by the paper. See evaluation/README.md."""
from typing import List, Dict
def LCS_length(seq1: List[int], seq2: List[int]) -> int:
    """计算两个序列的最长公共子序列长度"""
    m, n = len(seq1), len(seq2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]

def calculate_lkf_scores(correct_seq: List[int], pred_seq: List[int]) -> Dict[str, float]:
    """计算 L, K, F 指标"""
    # 检查序列有效性
    if not pred_seq or len(pred_seq) != 5 or set(pred_seq) != set(range(1, 6)):
        return {
            'L': 0, 'K': 10, 'F': 12,
            'normalized_L': 0,
            'normalized_K': 0,
            'normalized_F': 0,
            'total_score': 0,
            'is_valid': False
        }
    
    # 建立排名映射
    rank = {value: index for index, value in enumerate(correct_seq)}
    
    # 计算 F
    F = 0
    for current_pos, value in enumerate(pred_seq):
        correct_pos = correct_seq.index(value)
        F += abs(current_pos - correct_pos)
    
    # 计算 K
    K = 0
    for i in range(5):
        for j in range(i + 1, 5):
            if rank[pred_seq[i]] > rank[pred_seq[j]]:
                K += 1
    
    # 计算 L
    L = LCS_length(list(pred_seq), correct_seq)
    
    # 归一化
    normalized_L = (L / 5) * 100
    normalized_K = 100 - (K / 10) * 100
    normalized_F = 100 - (F / 12) * 100
    total_score = (normalized_L + normalized_K + normalized_F) / 3
    
    return {
        'L': L,
        'K': K,
        'F': F,
        'normalized_L': round(normalized_L, 2),
        'normalized_K': round(normalized_K, 2),
        'normalized_F': round(normalized_F, 2),
        'total_score': round(total_score, 2),
        'is_valid': True
    }

def absolute_accuracy(true_order: List[int], pred_order: List[int]) -> int:
    """完全正确率（0或1）"""
    if not pred_order or len(pred_order) != 5:
        return 0
    return 1 if true_order == pred_order else 0
