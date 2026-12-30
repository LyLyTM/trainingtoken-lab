# trainingtoken-lab

Kiểm chứng số học chính xác (Fraction) các con số trong abstract
**What Does a Training Token Buy? Contextual Information Gain Beyond
Perplexity Across Open Model Suites** (arXiv:2612.45730, Anton Kovalev,
Raphael Anaadumba, Nazim A. Belabbaci, Mohammad Arif Ul Alam, nộp
29/12/2026). Chỉ đọc abstract chính thức, không chạy mô hình gốc.
Thư viện chuẩn thuần, 11 test, benchmark 6 bảng.

## Abstract in gì

Loss held-out giảm có thể vì mô hình dùng ngữ cảnh tốt hơn, hoặc vì kỳ
vọng trước khi thấy ngữ cảnh cải thiện; đường loss đơn thuần không tách
được hai phần. Tác giả chấm mỗi token held-out hai lần — có ngữ cảnh và
dưới phân phối marginal theo ngữ cảnh của chính mô hình (dự đoán
next-token trung bình trên các ngữ cảnh tham chiếu) — hiệu hai surprisal
là contextual information gain (CIG), tức pointwise mutual information
giữa ngữ cảnh và token dưới mô hình. Đo trên **790 checkpoint công khai
từ 7 họ mô hình (14M–12B tham số)** và **206 held-out texts**, mọi xu
hướng xét so với nhiễu checkpoint-to-checkpoint của chính mô hình. Nơi
learning rate và hỗn hợp dữ liệu được ghi nhận là hằng số, loss **vẫn
giảm ở 173 lần ngân sách Chinchilla-optimal**. Ở cùng số token huấn
luyện, mô hình lớn cải thiện nhanh hơn mỗi lần gấp đôi trên **cả 4 thang
kích thước** (cùng dữ liệu, khác kích thước); dạng scaling cộng tính dự
đoán không phụ thuộc kích thước. Muộn trong huấn luyện, chỉ Pythia
**70M và 160M** suy thoái. Thành phần unconditional được học sớm: nó
cung cấp **40–54% mức giảm loss trong 1.000 step đầu của 12 Pythia
runs**; sau đó, với reference phủ đủ từ vựng đánh giá, nó cung cấp
**dưới 3% ở 13/15 runs**. Với reference nhỏ, cùng thành phần trông như
trôi, nhưng đó là sai số hệ thống của ước lượng, tỉ lệ với tỉ lệ token
đánh giá mà reference thiếu. Bài viết trước corpus huấn luyện có lợi thế
mỗi token so với bài sau, nằm ở thành phần unconditional, xuất hiện
trong vòng 1.000 step ở mọi kích thước, và đếm token không cần mô hình
tái tạo được nó. Abstract không in: mức loss/CIG tuyệt đối, độ dốc loss
ở 173×, số token mỗi step/text, độ lớn lợi thế bài cũ, độ lớn nhiễu
checkpoint, hệ số tỉ lệ của drift, hay khoảng tin cậy nào.

## Phát hiện chính

1. **Quy mô đo lớn nhưng không độc lập.** 790 checkpoint/7 họ = trung
   bình 112,86 checkpoint/họ; 790 × 206 = 162.740 cặp checkpoint-text,
   chấm hai lần/token. Nhưng checkpoint dọc một run tương quan mạnh với
   nhau, và tổng số token trong 206 text không in — nên "790" là số điểm
   đo dọc các quỹ đạo, không phải 790 mô hình độc lập. Dải kích thước
   14M–12B là 857,14× (9,743 lần gấp đôi).
2. **Unconditional sớm chiếm gần nửa mức giảm, dải rộng.** 40–54% trong
   1.000 step đầu (12 runs): dải rộng 14 điểm, hai đầu tỉ lệ 1,35×,
   trung điểm 47%. Nếu hai thành phần cùng dấu, contextual tương ứng
   46–60% — tức ngay cả sớm, phần ngữ cảnh cũng chỉ quanh một nửa.
   Abstract không in mức giảm loss tuyệt đối trong 1.000 step đó, nên
   40–54% của một mức giảm lớn hay nhỏ đều tương thích.
3. **Muộn: tỉ trọng co ít nhất 13,33–18×, nhưng mẫu số đổi và dấu mơ
   hồ.** Dưới 3% ở 13/15 runs (86,67%); 2/15 runs ngoại lệ (13,33%) độ
   lớn không in. Mẫu số sớm là 12 runs, muộn là 15 runs — abstract không
   giải thích 3 runs thêm, nên hai con số không so trực tiếp được trên
   cùng tập. Và "dưới 3%" có lỗ dấu: đồ chơi tổng giảm 1, unconditional
   *xấu đi* 0,1 cho tỉ trọng −10%, vẫn dưới 3% theo nghĩa đen nhưng câu
   chuyện ngược hẳn. Nếu cả hai cùng dấu, contextual/unconditional muộn
   > 32,33×.
4. **"Vẫn giảm ở 173× Chinchilla" không kèm độ dốc.** 173× là 7,4346 lần
   gấp đôi ngân sách vượt tối ưu, nhưng abstract không in loss giảm bao
   nhiêu mỗi lần gấp đôi ở vùng đó — mọi độ dốc dương, kể cả nhỏ tùy ý
   và dưới nhiễu checkpoint, đều tương thích với câu chữ, dù tác giả nói
   xu hướng được xét so với nhiễu. Quy đổi điều kiện: nếu mốc tối ưu
   ~20 token/tham số (không in trong abstract) thì 173× ≈ 3.460
   token/tham số.
5. **4/4 thang nghiêng cùng chiều là bằng chứng vừa phải, không kèm độ
   lớn.** Sign test một phía nếu 4 thang độc lập: 1/16 = 6,25% (hai
   phía 12,50%) — chưa qua ngưỡng 5% quen thuộc, và các thang dùng chung
   dữ liệu/phương pháp nên độc lập là giả định mạnh. Độ lớn chênh tốc độ
   mỗi thang không in.
6. **Hai khẳng định định tính 0 con số.** Lợi thế bài trước corpus:
   không độ lớn mỗi token, không số bài hai nhóm; việc đếm token thuần
   tái tạo được nó gợi ý nó là hiệu ứng tần suất unconditional — điểm
   mạnh diễn giải, nhưng không kiểm chứng được độ lớn. Drift của
   reference nhỏ tỉ lệ với tỉ lệ token thiếu, nhưng cả hệ số lẫn tỉ lệ
   thiếu đều không in. Suy thoái muộn chỉ ở 70M/160M (tỉ lệ 2,2857×)
   nhưng mẫu số tổng số mô hình Pythia được xét không in.

## Chạy

```bash
python3 -m unittest -v   # 11 test
python3 benchmark.py     # 6 bảng
```

## English summary

Exact-arithmetic (Fraction) audit of the training-token/CIG abstract
(arXiv:2612.45730). The 790 checkpoints span only 7 families (112.86 per
family, correlated along runs) over 206 texts — 162,740 checkpoint-text
pairs scored twice per token, with total token count unprinted. The
unconditional term supplies 40–54% of the early loss fall (14-point band,
1.35x between ends) and under 3% late in 13/15 runs — a share shrinkage
of at least 13.33–18x, but the denominator shifts from 12 early runs to
15 late runs unexplained, 2/15 exceptions are unquantified, and "under
3%" admits negative shares (unconditional worsening). Loss "still
falling" at 173x the Chinchilla-optimal budget (7.43 doublings past
optimal) comes with no slope, and 4/4 size ladders favoring larger models
is a 1/16 = 6.25% one-sided sign test if independent, with no effect
sizes printed.
