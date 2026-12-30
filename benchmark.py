"""6 bảng kiểm chứng từ số trong abstract arXiv:2612.45730."""
import math
from fractions import Fraction as F

import trainingtoken_lab as L


def pct(v):
    return f"{float(v) * 100:.2f}%"


print("== Bảng 1: quy mô đo — 790 checkpoint, 7 họ, 206 text ==")
print(f"checkpoint/họ TB {L.CHECKPOINTS / L.FAMILIES:.2f}; cặp checkpoint-text "
      f"{L.checkpoint_text_pairs():,} (chấm 2 lần/token -> "
      f"{2 * L.checkpoint_text_pairs():,} lượt ở mức cặp; tổng token không in)")
print(f"dải kích thước 14M-12B = {float(L.size_ratio()):.2f}x "
      f"({math.log2(float(L.size_ratio())):.3f} lần gấp đôi)")

print("\n== Bảng 2: unconditional sớm 40-54% (1.000 step đầu, 12 runs) ==")
print(f"dải rộng {float((L.UNCOND_EARLY_HI - L.UNCOND_EARLY_LO) * 100):.0f} điểm, "
      f"tỉ lệ hai đầu {float(L.UNCOND_EARLY_HI / L.UNCOND_EARLY_LO):.4f}x, "
      f"trung điểm {pct((L.UNCOND_EARLY_LO + L.UNCOND_EARLY_HI) / 2)}")
print(f"contextual tương ứng {pct(L.contextual_share(L.UNCOND_EARLY_HI))}-"
      f"{pct(L.contextual_share(L.UNCOND_EARLY_LO))} nếu cả hai cùng dấu")

print("\n== Bảng 3: unconditional muộn dưới 3% ở 13/15 runs ==")
print(f"đạt {L.LATE_OK}/{L.LATE_RUNS} = {pct(F(L.LATE_OK, L.LATE_RUNS))}; "
      f"ngoại lệ {pct(L.late_exception_fraction())} độ lớn không in")
print(f"tỉ trọng co tối thiểu {float(L.share_drop_factor(L.UNCOND_EARLY_LO)):.2f}-"
      f"{float(L.share_drop_factor(L.UNCOND_EARLY_HI)):.2f}x; contextual/unconditional "
      f"muộn > {float(L.contextual_share(L.UNCOND_LATE_MAX) / L.UNCOND_LATE_MAX):.2f}x "
      f"nếu cả hai cùng dấu")
print(f"mẫu số đổi 12 runs sớm -> 15 runs muộn (chênh {L.LATE_RUNS - L.EARLY_RUNS}); "
      f"abstract không giải thích 3 runs thêm")
# Đồ chơi dấu: tổng giảm 1, unconditional xấu đi 0,1
print(f"đồ chơi dấu: tổng giảm 1, unconditional tăng 0,1 -> tỉ trọng "
      f"{pct(L.unconditional_share(F(-1, 10), F(1)))} vẫn 'dưới 3%' theo nghĩa đen")

print("\n== Bảng 4: 173x Chinchilla loss vẫn giảm ==")
print(f"173x = {math.log2(173):.4f} lần gấp đôi ngân sách vượt tối ưu; "
      f"abstract không in độ dốc nên 'vẫn giảm' tương thích mọi độ dốc dương, "
      f"kể cả nhỏ tùy ý")
print(f"nếu lấy mốc quen thuộc ~20 token/tham số (không in trong abstract) "
      f"thì 173x tương ứng ~{173 * 20:,} token/tham số — chỉ là quy đổi điều kiện")

print("\n== Bảng 5: 4/4 thang kích thước mô hình lớn nhanh hơn ==")
print(f"sign test một phía nếu độc lập: {L.sign_test_all()} = "
      f"{pct(L.sign_test_all())}; hai phía {pct(2 * L.sign_test_all())}; "
      f"độ lớn chênh mỗi thang không in, thang có thể không độc lập")

print("\n== Bảng 6: suy thoái muộn và lợi thế bài cũ ==")
print(f"chỉ Pythia {L.DEGRADE_M[0]}M/{L.DEGRADE_M[1]}M suy thoái muộn "
      f"(tỉ lệ {L.DEGRADE_M[1] / L.DEGRADE_M[0]:.4f}x); mẫu số tổng số mô hình "
      f"Pythia xét suy thoái không in")
print("lợi thế bài trước corpus: 0 con số độ lớn trong abstract; xuất hiện "
      "trong 1.000 step ở mọi kích thước, đếm token không mô hình tái tạo được")
print("drift reference nhỏ = hệ số x tỉ lệ token thiếu; cả hệ số lẫn tỉ lệ "
      "thiếu đều không in nên độ lớn drift không kiểm chứng được từ abstract")
