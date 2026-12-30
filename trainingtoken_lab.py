"""Kiểm chứng số học chính xác (Fraction) abstract arXiv:2612.45730.

What Does a Training Token Buy? Contextual Information Gain Beyond
Perplexity Across Open Model Suites (Anton Kovalev, Raphael Anaadumba,
Nazim A. Belabbaci, Mohammad Arif Ul Alam, nộp 29/12/2026).
Chỉ dùng số in trong abstract chính thức; không chạy mô hình gốc.
"""
from fractions import Fraction as F

# --- Số in trong abstract ---
CHECKPOINTS = 790
FAMILIES = 7
SIZE_MIN_M = 14            # 14M tham số
SIZE_MAX_M = 12000         # 12B tham số
TEXTS = 206                # held-out texts
CHINCHILLA_MULT = 173      # loss vẫn giảm ở 173x ngân sách Chinchilla-optimal
LADDERS = 4                # model-size ladders, mô hình lớn nhanh hơn cả 4
DEGRADE_M = (70, 160)      # chỉ Pythia 70M và 160M suy thoái muộn
UNCOND_EARLY_LO = F(40, 100)   # unconditional 40-54% mức giảm loss
UNCOND_EARLY_HI = F(54, 100)   # trong 1.000 step đầu, 12 Pythia runs
EARLY_STEPS = 1000
EARLY_RUNS = 12
UNCOND_LATE_MAX = F(3, 100)    # sau đó dưới 3% ở 13/15 runs
LATE_OK, LATE_RUNS = 13, 15
# Abstract không in: mức loss/CIG tuyệt đối, độ dốc loss ở 173x, số token
# mỗi step/text, độ lớn lợi thế bài cũ, nhiễu checkpoint-to-checkpoint,
# hệ số tỉ lệ của drift theo reference nhỏ, hay CI của bất kỳ xu hướng nào.


def checkpoint_text_pairs():
    """Mỗi token được chấm hai lần (có ngữ cảnh + marginal), nên số lượt
    chấm ở mức cặp checkpoint-text là gấp đôi — nhưng tổng số token
    trong 206 text không in, nên không suy ra được tổng lượt chấm token."""
    return CHECKPOINTS * TEXTS


def size_ratio():
    return F(SIZE_MAX_M, SIZE_MIN_M)


def unconditional_share(uncond_fall, total_fall):
    """Tỉ trọng unconditional trong mức giảm loss. Có dấu: nếu unconditional
    xấu đi (fall âm) trong khi tổng vẫn giảm, tỉ trọng âm — vẫn 'dưới 3%'
    theo nghĩa đen nhưng câu chuyện ngược hẳn."""
    return uncond_fall / total_fall


def contextual_share(uncond_share):
    """Phần còn lại của mức giảm, giả định phân rã cộng tính hai thành phần
    và cả hai cùng dấu với tổng."""
    return 1 - uncond_share


def sign_test_all(ladders=LADDERS):
    """Xác suất cả `ladders` thang đều nghiêng một chiều nếu mỗi thang là
    đồng xu độc lập (một phía). Abstract không in độ lớn chênh lệch."""
    return F(1, 2 ** ladders)


def late_exception_fraction():
    return F(LATE_RUNS - LATE_OK, LATE_RUNS)


def share_drop_factor(early_share, late_max=UNCOND_LATE_MAX):
    """Hệ số co tối thiểu của tỉ trọng unconditional từ sớm sang muộn."""
    return early_share / late_max


def drift(missing_share, coefficient):
    """Drift của reference nhỏ tỉ lệ với tỉ lệ token reference thiếu.
    Abstract in quan hệ tỉ lệ nhưng không in hệ số hay tỉ lệ thiếu,
    nên độ lớn drift không đọc được từ abstract."""
    return coefficient * missing_share
