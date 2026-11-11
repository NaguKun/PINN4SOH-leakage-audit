# Ghi chú: PINN4SOH — benchmark không rò rỉ, gray-box F, UQ

**Hướng paper hiện tại (cập nhật 2026-10-12):** *Rethinking evaluation of physics-informed SOH estimation: leakage-free benchmark + calibrated uncertainty.*
1. Chỉ ra và định lượng rò rỉ trong protocol của PINN4SOH (cycle index và 16 đặc trưng đều min-max theo vòng đời từng pin, kể cả pin test).
2. Protocol không rò rỉ; đánh giá lại PINN4SOH, PIKAN và baseline.
3. UQ đã calibrate (conformal).
4. Gray-box F chỉ là phân tích phụ (tham số vật lý). Gray-box riêng lẻ chưa đủ mới (PIKAN, PiDDM) và không thắng MLP.

## 0. Benchmark rò rỉ (Kaggle, xong 2026-10-14)

| Protocol | cycle index | 16 đặc trưng sạc |
|---|---|---|
| P0 (bài gốc) | min-max từng pin | min-max theo vòng đời từng pin |
| P1 | chia hằng số từ tập train | min-max theo vòng đời từng pin |
| P2 (không rò rỉ) | chia hằng số từ tập train | min/max của tập train |

Còn một rò rỉ nhỏ chưa xử lý: lọc ngoại lai 3-sigma (`delete_3_sigma`) vẫn dùng thống kê của toàn bộ vòng đời từng pin test.

```bash
# Chạy local
.venv/bin/python run_benchmark.py --models mlp graybox --save_folder results/benchmark   # 7 nhóm × 2 model × 3 protocol × 10 lần
.venv/bin/python "results analysis/benchmark summary.py" results/benchmark            # bảng RMSE + tỉ lệ so với P0

# Kaggle (chạy treo, tối đa 12h/kernel, 4 CPU)
bash kaggle/push.sh update                                              # sau khi sửa code
bash kaggle/push.sh kernel pinn4soh-bench-mlp "['--models', 'mlp']"
~/Library/Python/3.9/bin/kaggle kernels status natsukiseba/pinn4soh-bench-mlp
~/Library/Python/3.9/bin/kaggle kernels output natsukiseba/pinn4soh-bench-mlp -p out_mlp
```

Kernel đã push ngày 2026-10-12: `natsukiseba/pinn4soh-bench-mlp`, `natsukiseba/pinn4soh-bench-graybox` (riêng tư). Dataset: `natsukiseba/pinn4soh-code`.
Lưu ý Kaggle: upload file `.zip` thì dataset không bao giờ được tạo (lỗi ngầm phía server) → `push.sh` đổi đuôi thành `.bin`.

### Kết quả (10 lần lặp/cấu hình, 420 lần chạy, 0 lỗi; dữ liệu ở `results/benchmark/`)

RMSE trung bình trên tập test (p-value: Mann-Whitney, 10 vs 10):

| Dataset | MLP P0 | MLP P1 | MLP P2 | Gray-box P0 | Gray-box P1 | Gray-box P2 | Gray-box/MLP ở P2 (p) |
|---|---|---|---|---|---|---|---|
| HUST | 0.0098 | 0.0197 | 0.0198 | 0.0131 | 0.0233 | 0.0229 | 1.16 (0.02) |
| XJTU-2C | 0.0089 | 0.0091 | 0.0101 | 0.0074 | 0.0080 | 0.0103 | 1.01 (0.38) |
| XJTU-3C | 0.0131 | 0.0142 | 0.0115 | 0.0139 | 0.0144 | 0.0103 | 0.90 (0.27) |
| XJTU-R2.5 | 0.0104 | 0.0107 | 0.0114 | 0.0094 | 0.0099 | 0.0111 | 0.97 (0.16) |
| XJTU-R3 | 0.0107 | 0.0102 | 0.0140 | 0.0119 | 0.0083 | 0.0109 | **0.78 (<0.001)** |
| XJTU-RW | 0.0135 | 0.0153 | 0.0133 | 0.0169 | 0.0121 | 0.0088 | **0.66 (0.03)** |
| XJTU-satellite | 0.0106 | 0.0108 | 0.0120 | 0.0105 | 0.0105 | 0.0117 | 0.98 (0.47) |

Kết luận:
1. **HUST: rò rỉ cycle index rất lớn và có ý nghĩa.** MLP 0.0098 → 0.0197 (×2.0, p = 0.0002). Gần như toàn bộ đến từ cycle index (P0 → P1); bỏ rò rỉ đặc trưng (P1 → P2) không đổi gì với MLP (p = 0.85).
2. **XJTU: rò rỉ cycle index nhỏ**, với MLP không có ý nghĩa ở 4/6 batch. Không phải do tuổi thọ đồng đều: 3C (CV 0.29) và RW (CV 0.25) phân tán ngang HUST (CV 0.21). Giả thuyết chưa kiểm tra: đặc trưng sạc của XJTU đủ thông tin nên model ít dựa vào t.
3. **Chuẩn hóa đặc trưng bằng thống kê train (P2) không phải "chỉ bỏ rò rỉ":** RMSE tăng ở 2C, R2.5, R3, satellite (+10–31%) nhưng giảm ở 3C, RW. Chuẩn hóa từng pin cũng đóng vai trò hiệu chỉnh giữa các pin, nên hiệu ứng bị lẫn. Không nên claim "rò rỉ đặc trưng" là lớn.
4. **Gray-box ở protocol không rò rỉ (P2): thắng 2 (R3, RW), hòa 4, thua 1 (HUST)** so với MLP. Ở P0 gray-box thua 4/7 — rò rỉ làm thiệt cho gray-box, vì định luật bị ép đạt cuối đời tại s = 1.
5. **Tham số vật lý (P2):** XJTU p = 3.46–3.51 (std 0.01–0.03) ở mọi batch, nhưng giá trị khởi tạo là 3.5 → rất có thể p đứng yên, chưa claim được. HUST z = 0.60 ± 0.05, p = 2.26 ± 0.28, khác pilot (z ≈ 0.52, p ≈ 3) → tham số phụ thuộc protocol.

## 1. Môi trường

Máy không có torch toàn cục. Dùng venv riêng (không commit `.venv`):

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python torch "pandas<2" "numpy<2" scikit-learn scipy
```

Dataloader gốc lỗi `TypeError` (LossySetitemError) với pandas 3; đã sửa bằng `astype(float)` (kết quả `per_battery` giống hệt bản gốc, đã so tensor). Kaggle chạy được với pandas 2.3.3 / numpy 2.1.3 / torch 2.11.

## 2. Code đã thay đổi (chưa commit)

| File | Nội dung |
|---|---|
| `Model/Model.py` | Thêm `BoundedParam`, `GrayBoxF`; `PINN` chọn F theo `args.F_type` (`mlp` mặc định, `graybox`), thêm loss `lambda_r·mean(r²)` |
| `dataloader/dataloader.py` | Tùy chọn `cycle_norm`: `per_battery` (mặc định, như bài gốc) hoặc `global` (cycle / hằng số lấy từ tập train) |
| `main_graybox.py` (mới) | Script chạy XJTU / HUST |
| `results analysis/graybox curve fit.py` (mới) | Fit định luật trực tiếp vào đường cong dung lượng từng pin |
| `dataloader/dataloader.py` | Thêm `feature_norm`: `per_battery` (mặc định) hoặc `train`; thêm `astype(float)` để chạy được với pandas 2/3 |
| `run_benchmark.py` (mới) | Chạy lưới dataset × model × protocol song song |
| `results analysis/benchmark summary.py` (mới) | Tổng hợp RMSE từ log |
| `kaggle/` (mới) | `kernel_template.py`, `push.sh` |

### Định luật trong `GrayBoxF`

$$u_t = -\tfrac12\left(k_1 z\, s^{z-1} + k_2 p\, s^{p-1}\right) + \epsilon\, r(x,t,u),\qquad s=(t+1)/2$$

- $k_1, k_2 \ge 0$ dự đoán từ 16 đặc trưng sạc; $z, p$ là tham số toàn cục, bị chặn.
- Preset (lấy từ kết quả curve fit, mục 4):
  - `ncm` (XJTU): $z = 0.5$ cố định, $p \in [1.5, 6]$, khởi tạo 3.5
  - `lfp` (HUST): $z \in [0.3, 0.8]$ khởi tạo 0.5, $p \in [1.5, 6]$ khởi tạo 3
- `--knee onset`: knee thành $k_2\, g(s - s_0(x))^p$ với onset riêng từng mẫu. **Không khuyến nghị** (xem mục 5).
- Không dùng co giãn thời gian $s/\tau(x)$: thừa, vì $k_1, k_2$ hấp thụ $\tau^{-z}, \tau^{-p}$.

## 3. Lệnh chạy

```bash
# Gray-box, chuẩn hóa global (mặc định của main_graybox.py)
.venv/bin/python main_graybox.py --data XJTU --batch 2C --F_type graybox --experiments 10
.venv/bin/python main_graybox.py --data HUST --F_type graybox --experiments 10

# MLP gốc để so sánh (cùng chuẩn hóa)
.venv/bin/python main_graybox.py --data XJTU --batch 2C --F_type mlp --experiments 10
.venv/bin/python main_graybox.py --data HUST --F_type mlp --experiments 10

# Protocol gốc (có rò rỉ tuổi thọ)
... --cycle_norm per_battery

# Tham số khác: --lambda_r (mặc định 1.0), --res_scale (0.1), --knee power|onset, --cycle_scale
# Chẩn đoán curve fit
PYTHONPATH=. .venv/bin/python "results analysis/graybox curve fit.py"

# Đọc kết quả
for f in results/<folder>/*/Experiment*/logging.txt; do echo "$f: $(grep '\[Test\]' $f | tail -1 | sed 's/.*RMSE://') $(grep '\[Physics\]' $f | tail -1 | sed 's/.*\[Physics\]//')"; done
```

Kết quả lưu ở `results/<save_folder>/<DATA>-<F_type>[-onset]-c_<cycle_norm>-f_<feature_norm>/ExperimentN/logging.txt` (các thư mục pilot cũ trong `results/graybox_pilot*` dùng tên kiểu cũ `-<cycle_norm>`).

## 4. Kết quả pilot (3 lần lặp, chỉ XJTU-2C và HUST)

RMSE trung bình trên tập test:

| Dataset | Chuẩn hóa | MLP gốc | Gray-box preset cũ | Gray-box preset mới |
|---|---|---|---|---|
| XJTU-2C | per_battery (rò rỉ) | 0.0083 | 0.0069 | – |
| XJTU-2C | global | 0.0077 | 0.0084 | **0.0076** ($p$ ≈ 3.48–3.50) |
| HUST | per_battery (rò rỉ) | 0.0107 | 0.0136 | – |
| HUST | global | **0.0204** | 0.0216 | 0.0235 ($z$ ≈ 0.51–0.53, $p$ ≈ 2.86–3.23) |

Sweep trên HUST (global, preset mới):

| Cấu hình | RMSE | $z$ | $p$ |
|---|---|---|---|
| `lambda_r = 0.1` | 0.0247 | 0.49–0.52 | 2.71–3.66 |
| `lambda_r = 0.3` | 0.0229 | 0.48–0.54 | 2.42–2.75 |
| `lambda_r = 1` | 0.0235 | 0.51–0.53 | 2.86–3.23 |
| `lambda_r = 1`, `--knee onset` | 0.0236 | 0.51–0.56 | 1.94–2.60 |

Curve fit trực tiếp (`results/graybox_pilot/curve_fit.csv`):

| | HUST (LFP, 77 pin) | XJTU (NCM, 55 pin) |
|---|---|---|
| Một số hạng $s^z$ | $z$ ≈ 2.2 | $z$ ≈ 3 |
| Tốt nhất theo AIC | hai số hạng: 74/77 | hai số hạng 29, một số hạng 25 |
| Hai số hạng | $z$ ≈ 0.48, $p$ ≈ 3.0, xác định tốt | $z$ chạm cận 1.0 ở 84% pin, $p$ ≈ 3.5–4.2 |

## 5. Phát hiện chính

1. **Rò rỉ tuổi thọ trong protocol gốc.** Cycle index được min-max theo từng pin, kể cả pin test, nên $t = 1$ luôn là chu kỳ cuối của pin đó. Bỏ rò rỉ làm RMSE của MLP trên HUST tăng gần gấp đôi (0.0107 → 0.0204). Có thể là một đóng góp phụ, cần xác nhận trên mọi batch với 10 lần lặp.
2. **Dạng định luật đúng cho các dataset này là $\sqrt{s}$ + knee $s^3$**, không phải các định luật đầu đời $(Ah)^{0.55}$ hay $\sqrt{Q}$ trong tài liệu, vì pin được chạy tới gần cuối đời. XJTU gần như không có pha $\sqrt{s}$.
3. **XJTU: gray-box ngang MLP** (0.0076 so với 0.0077). Nhưng $p$ nằm sát giá trị khởi tạo 3.5, chưa rõ là học được hay đứng yên.
4. **HUST: gray-box kém MLP khoảng 15%**, không đổi dù thay `lambda_r` hay dạng knee. Giả thuyết (chưa kiểm tra): `solution_u` giống hệt nhau ở hai model, F chỉ tác động qua PDE loss; MLP F thấy $u, u_x, u_t$ nên ràng buộc lỏng, gray-box F chỉ thấy $s, x$ nên ràng buộc chặt hơn và mâu thuẫn với dữ liệu.
5. **$z \approx 0.5$ rất ổn định** trên HUST ở mọi cấu hình: tín hiệu tốt cho claim tham số có ý nghĩa vật lý. $p$ kém ổn định hơn; onset $s_0$ bù trừ với $p$ nên làm hỏng khả năng xác định.

## 6. Việc cần làm tiếp

- [x] **Lấy kết quả benchmark Kaggle** (xem mục 0).
- [x] Thêm TJU và MIT (kết quả: mục "Đợt 2").
- [x] Kiểm tra $p$: **không xác định được** (mục "Đợt 2").
- [x] Ablation tắt phần vật lý (`--alpha 0 --beta 0 --tag nophys`): ở cả P0 và P2, PINN tốt hơn 0/11, kém hơn 4/11, hòa 7/11 → phần vật lý không giúp. Std của PINN thấp hơn chỉ ở 6/11 nhóm → claim "phương sai thấp hơn" của tác giả cũng không đứng.
- [x] P3 (đặc trưng tương đối nhân quả: hiệu so với trung bình ≤10 chu kỳ đầu đã quan sát, chia thang đo train) và P4 (P2 + P3, 32 đặc trưng). PINN: P4 so với P2 tốt hơn 4, kém 1, hòa 6 → cải tiến nhỏ, không phải phương pháp mới. Trên HUST/TJU-2/XJTU-2C, P3/P4 không lấy lại được lợi thế của P0 → lợi thế đó là rò rỉ. Dùng P3/P4 làm thí nghiệm kiểm soát cơ chế trong manuscript. Bước lọc 3-sigma vẫn chưa nhân quả.
- Tổng cộng 1.240 lần chạy PINN trong `results/benchmark/all_runs.csv`.
- [x] Kiểm tra tính mới (2026-10-14): chưa có bài báo nào; đã có GitHub issue #8 (hỏi về rò rỉ chuẩn hóa, không thí nghiệm), #2 (F nhận u_t nên PDE loss tầm thường), #3 (alpha = beta = 0 không kém hơn), và một reviewer của Nat. Comms lo ngại rò rỉ chung chung. PIKAN dùng y nguyên dataloader. BatteryML/BatteryLife fit scaler trên tập train.
- [x] Leakage probe (`results analysis/leakage probe.py`, `results/benchmark/leakage_probe.csv`): ở P0, gradient boosting chỉ dùng cycle index thắng PINN ở 6/11 nhóm.
- [x] Manuscript bản nháp đầy đủ: `paper/main.tex` (11 trang; `cd paper && tectonic -X compile main.tex`), bảng từ `paper/tables.py`, hình từ `paper/figures.py`. Cần: bổ sung tác giả cho các bib có "and others", tên tác giả, URL repo, chọn tạp chí.

### Ghi chú TJU / MIT (2026-10-14)
- `main_graybox.py` có `--data TJU|MIT`, `--batch 0|1|2` cho TJU, `--p_init`. TJU dùng preset `ncm`, MIT dùng `lfp`.
- `main_TJU.load_TJU_data` gốc chọn batch và chia test theo thứ tự `os.listdir()`, thứ tự này phụ thuộc hệ điều hành (macOS/Linux khác Windows). `main_graybox.load_TJU_data` dùng `sorted()` để cố định; trùng với chia của bài gốc nếu tác giả chạy trên Windows (NTFS trả về thứ tự chữ cái) — chưa xác minh.
- Siêu tham số dùng chung cho mọi dataset (alpha 0.7, beta 0.2, batch 256), khác cấu hình riêng của bài gốc cho TJU/MIT/HUST → số P0 sẽ không khớp bảng của bài gốc; so sánh giữa các protocol vẫn công bằng.
- Curve fit (median, hai số hạng `free`): MIT (LFP) $z$ chạm cận 1.0 ở 87% pin, $p \approx 6.5$ → **không có pha $\sqrt{s}$, knee rất gắt, khác hẳn HUST dù cùng LFP**; preset `lfp` (p ≤ 6) sẽ bị kẹt ở cận. TJU-NCA $z \approx 0.41$, $p \approx 4$; TJU-NCM $z \approx 0.51$, knee yếu; TJU-NCM_NCA một số hạng $z \approx 0.75$, không knee. ⇒ Dạng đường cong phụ thuộc điều kiện thí nghiệm nhiều hơn loại hóa học; claim "chemistry-aware" không đứng được.
- Preset được chọn từ curve fit trên toàn bộ pin (kể cả pin test) — một dạng rò rỉ nhẹ ở khâu thiết kế, cần nói rõ hoặc chỉ fit trên pin train.

### Đợt 2 (2026-10-14): TJU + MIT, kiểm tra p — 380 lần chạy, 0 lỗi; tổng 800 lần trong `results/benchmark/all_runs.csv`

RMSE trung bình (10 lần lặp):

| Dataset | MLP P0 | MLP P1 | MLP P2 | Gray-box P0 | Gray-box P1 | Gray-box P2 |
|---|---|---|---|---|---|---|
| MIT | 0.0103 | 0.0103 | **0.0039** | 0.0105 | 0.0104 | 0.0040 |
| TJU-0 | 0.0153 | 0.0137 | **0.0077** | 0.0168 | 0.0152 | 0.0085 |
| TJU-1 | 0.0114 | 0.0069 | **0.0060** | 0.0119 | 0.0093 | 0.0070 |
| TJU-2 | **0.0083** | 0.0098 | 0.0130 | 0.0072 | 0.0099 | 0.0138 |

Kiểm tra p (gray-box, P2): **p không học được.** XJTU: p cuối = 2.00 / 3.47 / 4.98 khi khởi tạo 2 / 3.5 / 5 (std ≈ 0.01), RMSE không đổi. HUST: 1.82 / 2.26 / 2.71 khi khởi tạo 2 / 3 / 5 — có dịch nhưng phụ thuộc điểm khởi tạo. TJU, MIT: p nằm ở giá trị khởi tạo, z = 0.50.

Kết luận đợt 2:
1. **Chuẩn hóa không chỉ "rò rỉ" mà còn "làm mất thông tin".** P2 (thống kê train) tốt hơn P0 rất nhiều trên MIT (×2.6), TJU-0 (×2.0), TJU-1 (×1.9); tệ hơn trên HUST (×2.0) và TJU-2 (×1.6). Chuẩn hóa theo vòng đời từng pin vừa lộ tương lai, vừa xóa thông tin tuyệt đối giữa các pin.
2. **Protocol làm đảo xếp hạng model.** Gray-box so với MLP: XJTU-RW thua ở P0 (1.25) nhưng thắng ở P2 (0.66); XJTU-R3 thua ở P0, thắng ở P2; XJTU-2C và TJU-2 thắng ở P0, hòa ở P2. ⇒ Kết luận "model nào tốt hơn" trên benchmark này phụ thuộc vào protocol chuẩn hóa.
3. **Gray-box không thắng MLP** ở P2: thắng 2, thua 3, hòa 6 / 11 nhóm.
4. **Tham số vật lý không xác định được** và thay p từ 2 đến 5 không đổi RMSE ⇒ số hạng vật lý trong kiến trúc kiểu PINN4SOH gần như không ràng buộc dự đoán. Bỏ claim về tham số vật lý.

Hướng paper đề xuất sau đợt 2: *protocol sensitivity of the PINN4SOH benchmark* (chuẩn hóa vừa rò rỉ vừa mất thông tin, đổi kết quả tới ×2.6 theo cả hai chiều, đảo xếp hạng model) + câu hỏi "phần vật lý có thực sự làm gì không" (ablation alpha = beta = 0) + UQ đã calibrate. Gray-box chỉ còn là kết quả âm.
- [ ] Kiểm tra code PIKAN và bài gốc có nhắc tới rò rỉ chưa (nếu đã có người chỉ ra thì mất tính mới).

- [ ] **Kiểm tra $p$ có xác định được không:** khởi tạo $p$ = 2.0 và 5.0 (sửa `PRESETS`), xem có hội tụ về cùng giá trị.
- [x] **Benchmark 10 lần lặp:** MLP vs gray-box trên 6 batch XJTU + HUST × P0/P1/P2 (mục 0).
- [ ] **Phần UQ:** deep ensemble (5 model) + split conformal trên tập valid; báo coverage và độ rộng khoảng.
- [ ] (Tùy chọn) Thử $k(x, u)$ để nới ràng buộc trên HUST; đổi lại tham số khó giải thích hơn.
- [ ] Đọc toàn văn PIKAN (J. Energy Storage 2026, github.com/USTC-AI4EEE/PIKAN) và PiDDM (arXiv 2607.29095); chạy lại PIKAN làm baseline.

## 7. Vấn đề còn tồn tại trong code

- `main_adaptation - fine-tuning.py` chưa load được checkpoint gray-box (thiếu `F_type`, `chemistry` trong args).
- Kỳ dị gần $s \to 0$: $s$ bị kẹp ở `s_min = 0.01`, tại đó đạo hàm theo $t$ bằng 0.
- `cycle_scale` tự động lấy từ danh sách pin load đầu tiên; đúng vì mọi hàm load đều load tập train trước, nhưng là ràng buộc ngầm.
- $s_0(x)$ (knee onset) chưa được ghi vào log.

## 8. Tài liệu liên quan

- PIKAN: https://github.com/USTC-AI4EEE/PIKAN (KAN + symbolic F, cùng 4 dataset, không UQ)
- PiDDM: https://arxiv.org/abs/2607.29095 (Arrhenius SEI + LLI trong loss)
- Selim, QREI 2026: https://onlinelibrary.wiley.com/doi/full/10.1002/qre.70186 (PINN + conformal, dữ liệu BESS)
- Zhu et al., AAAI 2026: https://ojs.aaai.org/index.php/AAAI/article/view/37143 (PINN + GMM uncertainty trên XJTU, không calibrate)
- Schmalstieg et al. 2014 (NMC), Wang et al. 2011 (LFP): các định luật suy giảm thực nghiệm

## 9. PC-DVN (Prefix-Causal Dual-View Network) — bắt đầu 2026-10-14

Theo kế hoạch người dùng gửi (method paper, có cổng go/no-go). Code: `pcdvn/harness.py` (bộ đánh giá + model), `pcdvn/run.py` (lưới), `pcdvn/summary.py` (thống kê theo pin, Wilcoxon cặp).

Protocol của harness (giống nhau cho mọi model): chia train/val/test theo **pin** (val = mỗi pin thứ 5 của tập train), kẹp đặc trưng theo phân vị 0.1–99.9 của train rồi chuẩn hóa mean/std của train, cycle / max cycle train, không lọc 3-sigma theo pin, nhãn SOH chuẩn hóa mean/std train cho model neural. Bài toán: ước lượng SOH tại chu kỳ t từ lịch sử x_1..x_t.

Model: cycle, ridge, gbm (cổ điển); abs (A0, MLP trên z_t + t); gru_abs (GRU trên cửa sổ 30 chu kỳ tuyệt đối); traj (A3, GRU trên lịch sử tương đối: hiệu so với baseline ≤10 chu kỳ đầu + delta); concat; fixed (A1, 0.5/0.5); gate (A2, cổng theo từng chiều).

Kết quả XJTU (6 nhóm, 13 pin test, 5 seed):
- concat/fixed/gate thắng abs có ý nghĩa (Wilcoxon theo pin p < 0.01), 5–6/6 nhóm.
- gate KHÔNG hơn fixed (tỉ lệ trung vị so với abs 0.870 vs 0.847) → theo cổng go/no-go, chưa có bằng chứng cho gate.
- gbm rất mạnh, nhất là ở 20% đầu vòng đời (0.564, p = 0.0005).
- Gate: alpha (trọng số nhánh tuyệt đối) giảm từ ~0.50 xuống 0.35–0.47 về cuối vòng đời — dựa vào quỹ đạo nhiều hơn khi có nhiều lịch sử.
- Đang chạy TJU/HUST/MIT local.

Kết quả đầy đủ PC-DVN (11 nhóm, 82 pin test, 5 seed, 495 lần chạy, `results/pcdvn/`):
- So với MLP (abs): GRU lịch sử tuyệt đối 0.81**, concat 0.87**, fixed 0.90**, gate 0.91** (trung vị tỉ lệ RMSE theo pin, Wilcoxon).
- gate vs fixed 1.00 (p = 0.62); gate vs concat p = 0.61; dual vs GRU tuyệt đối p ≥ 0.20 → **NO-GO cho gate/dual-view như đóng góp phương pháp** (theo đúng cổng của kế hoạch).
- Gradient boosting: ngang MLP cả vòng đời, tốt nhất ở 20% đầu đời (mọi model neural kém hơn có ý nghĩa); concat tốt hơn GB 10% cả vòng đời (p = 0.035).
- Gate: alpha giảm dần về cuối đời ở 11/11 nhóm, nhưng không cải thiện sai số.
- Cycle-only trong harness kém MLP 2.6 lần → harness không còn rò rỉ tuổi thọ.
- Đã đưa vào manuscript thành mục 4.5 "What works once the leak is removed" (Bảng 7, 8). Manuscript 12 trang.

## 10. Phản biện thử và đợt sửa (2026-10-15)

Phản biện thử (agent critic): major revision. Đã xử lý:
- M1: Holm trong mọi bảng; bootstrap theo pin + Wilcoxon theo pin (validation chia theo pin, seed cố định, lưu dự đoán) → `results/benchmark/revision/battery_level.csv`.
- M2: ô P5 (cycle theo pin + đặc trưng theo train) → thiết kế 2×2 (`factorial.csv`): đặc trưng theo pin làm mất thông tin, cycle theo pin là rò rỉ.
- M3: công khai việc gray-box tinh chỉnh bằng lỗi tập test; thu hẹp claim đảo xếp hạng (chỉ XJTU-R3).
- M4: tương đương PINN vs không vật lý ±5% (1.01 [0.99, 1.04] P0; 1.01 [0.96, 1.05] P2); chọn α/β bằng validation không giúp (`alpha_beta_selection.csv`).
- M5: validation chia theo pin cho cùng chiều P2/P0 ở 10/11 nhóm (`validation_scheme.csv`).
- M6: kiểm định harness theo từng dataset (lợi ích lịch sử tập trung ở MIT/TJU); bỏ "well-tuned".
- M7: bỏ bộ lọc 3-sigma → sai số tăng ở 10/11 nhóm, tới 42% (MIT).
- Kiểm tra số liệu độc lập: mọi bảng tái lập byte-cho-byte; đã sửa 2 lỗi nhỏ.
Chưa làm: chạy PINN trong harness (thay bằng validation theo pin), cross-validation nhiều fold theo pin, bổ sung tác giả đầy đủ cho bib, URL repo, tên tác giả.
Script: `results analysis/revision analysis.py`. Tải kết quả Kaggle: lệnh `kaggle kernels output` có thể treo — giới hạn thời gian bằng cách chạy nền + kill (macOS không có `timeout`).

## 11. Huấn luyện gộp + UQ (Kaggle GPU, 2026-10-15)

Code: harness có `--pool group|dataset|all`, `--onehot`, lưu dự đoán validation; model `gbmq` (phân vị 5/50/95%); `pcdvn/uq.py` (ensemble Gaussian, split conformal, normalized conformal, CQR, calibrate gộp theo dataset); `pcdvn/pool_analysis.py`. Kaggle GPU: `bash kaggle/push.sh kernel-gpu <slug> "[[run.py args], ...]"` (T4). Kết quả: `results/pcdvn_v2` (9 model × 11 nhóm × 5 seed, có val preds; gbmq chạy local), `results/pcdvn_pool`.

Huấn luyện gộp (so với cùng model huấn luyện riêng từng nhóm, theo pin):
- Trong XJTU (6 batch): MLP −19% (đầu đời −27%) có ý nghĩa; GRU 0.64 (không ý nghĩa); GB không lợi. TJU: không khác.
- Gộp cả 4 dataset: hại hầu hết (tới ×2.1, GRU trên MIT), kể cả có one-hot → chuyển giao âm.
- Đầu đời trên XJTU: model neural gộp vẫn không thắng GB (1.20–1.39, không ý nghĩa) → **không có model đầu đời mới**.

UQ (coverage danh nghĩa 0.90, trung bình theo 82 pin test, CI bootstrap):
- Ensemble Gaussian 0.46–0.48 (41–46/82 pin phủ < 50%); phân vị GB thô 0.60.
- Split conformal trên pin validation 0.87–0.90; CQR 0.91; conformal gộp theo dataset 0.89–0.91 (≤ 1 pin phủ < 50%); XJTU: MLP 0.81 → 0.93, GRU 0.89 → 0.98 (khoảng rộng hơn 25–28%). HUST/MIT chỉ có 1 nhóm nên "gộp calibrate" = conformal thường. Model neural dùng pin validation để early stopping → vi phạm nhẹ giả định conformal (đã ghi trong bài). GB trên Kaggle lệch tới 6% so với local do khác phiên bản sklearn.
- Đã thêm vào manuscript: mục "Calibrated uncertainty and pooled training" (Bảng 12, 13). Manuscript 16 trang, 13 bảng.

## 12. Raw data: đường cong sạc và đoạn sạc ngắn (2026-10-16)

Raw data trên Kaggle: XJTU (`abhayjk/xjtu-battery-dataset`), HUST (`abhayjk/hust-battery-dataset`), MIT (`rickandjoe/mit-battery-degradation-dataset`), TJU tải từ Zenodo 6405084 (kernel bật internet). Trích xuất: `rawcurves/extract.py` (Q(V) của pha sạc CC trên lưới 128 điểm, Q tương đối so với cận dưới, nhãn = dung lượng xả / danh định) → `data/curves/`. Đối chiếu nhãn: `rawcurves/check_alignment.py` (so khớp dãy con vì bản tiền xử lý bỏ một số chu kỳ).
- Nhãn khớp: XJTU 2C, 3C, R2.5; ~60% pin TJU-0/1. Không khớp: XJTU R3, RW, satellite; một số pin TJU (CY45, một phần CY25); toàn bộ TJU-2 (nhãn tiền xử lý thấp hơn raw ~1.8% đầu đời rồi hội tụ). Chưa rõ tác giả lấy nhãn từ đâu.
- Raw TJU có chu kỳ dung lượng xả ~0 và chu kỳ xả hai lần → bộ lọc nhãn (0.5 < SOH < 1.1, lệch ≤ 0.03 so với trung vị trượt 11 chu kỳ) trong `harness.read_curves`.

Kết quả (harness `--source curves`, `pcdvn/partial.py`):
1. **Bẫy proxy của nhãn:** chỉ một con số `qc` (tổng dung lượng sạc) đạt RMSE 3.5 (XJTU) / 2.3 (TJU) ×1e-3, giải thích gần hết độ chính xác của model trên toàn bộ đường cong (1.6–2.7). Sạc đầy từ cạn → dung lượng sạc ≈ dung lượng xả → bài toán tầm thường. Bài TC-SOH (arXiv 2606.16434) dùng toàn bộ CC-CV + SOC trên cùng 4 dataset, nhiều khả năng dính bẫy này.
2. **Đoạn sạc ngắn (thực tế):** gradient boosting trên các điểm Q(V) trong cửa sổ (`gbmw`) thắng baseline ΔQ ở 12/12 cửa sổ TJU (1.2–2.7×) → hình dạng đường cong có thông tin vượt ΔQ.
3. **Model deep không thắng:** CNN/Transformer train với cửa sổ ngẫu nhiên kém `gbmw` ở mọi cửa sổ TJU (1.4–2.6×) và 7–12/12 cửa sổ XJTU; model neural train riêng cho cửa sổ ≈ GB (0.92–1.11, không ý nghĩa). `gbmh` (thêm lịch sử) ≈ `gbmw`.
4. Lỗi gặp phải: GPU hết bộ nhớ khi Transformer dự đoán lô 4096 (đã giảm 1024); lưới điện áp phân vị loại oan pin có quy trình sạc khác (đã đổi sang max của trung vị từng pin).
Script: `pcdvn/partial_analysis.py`, `pcdvn/curve_analysis.py`; kết quả `results/pcdvn_curves*`, `results/partial`.

## 13. Gộp sạc đầy thỉnh thoảng + đoạn sạc ngắn (Kalman, 2026-10-16)

`pcdvn/fusion.py`: bộ lọc nhân quả, trạng thái (SOH, tốc độ suy giảm, độ lệch riêng của từng pin cho ước lượng đoạn sạc ngắn); quan sát: GB trên cửa sổ (mỗi chu kỳ) + dung lượng sạc khi sạc đầy (mỗi N chu kỳ, ánh xạ tuyến tính sang SOH). Biến thể: kf, kf-nobias, shrink (độ lệch = trung bình co rút), chọn trên validation (`select`). Chạy Kaggle CPU (`pinn4soh-fusion`), kết quả `results/fusion`, bảng `paper/tables/fusion.tex`.
Kết quả: `select` tốt hơn nguồn đơn lẻ tốt hơn có ý nghĩa chỉ 1/32 cấu hình (Holm). Giúp khi cửa sổ ít thông tin + sạc đầy thường xuyên (TJU 0.1 V cao: 7.24 → 3.12/4.40 với N = 10/25), nhưng LOCF + xu hướng đã gần bằng (3.78). → Không claim phương pháp; chỉ một đoạn trong Thảo luận. Phần mô tả đầy đủ để dành ở `paper/sec_fusion.tex` (chưa đưa vào bài).

## 14. HUST + MIT raw curves, CCP pretraining (2026-10-16)
- MIT raw cells are matched to the preprocessed files one-to-one (Hungarian on the matched share, `rawcurves/match_mit.py`): 125 batteries map to 125 distinct cells; 81 of them match ≥95% of the capacity sequence.
- Curve experiments (`results/pcdvn_curves_hm`, kernel pinn4soh-curves-hm; median battery RMSE ×1e-3):
  - HUST: charged capacity alone (qc) 0.94, full-curve GBM 0.81, versus 19.3 for GBM on the 16 features. The label-proxy effect is ~20×, which confirms the XJTU/TJU finding.
  - HUST, partial windows without scalars: 3.3–3.45 V 11.7–14.0; 3.45–3.58 V 8.4–11.3.
  - MIT: curve models are worse than the 16 features (GBM 6.7 vs 2.2; GRU 5.9 vs 1.1), and qc alone is only 12.9. Likely reason: the CC segment depends on each cell's own fast-charge protocol (72 protocols) and stops before the CV phase, while the features include CV-phase and current statistics.
  - Raw MIT labels are not noisier than the preprocessed ones (RMS around the 11-cycle median 0.29e-3 vs 0.30e-3).
- New method (in progress): charge-curve completion pretraining (CCP), `pcdvn/fewshot.py`, `pcdvn/run_fewshot.py`, `pcdvn/fewshot_analysis.py`.
  - Pretraining is leave-source-out. It reconstructs Q(V) from a random window, uses Fourier features of absolute voltage, and has a cross-attention decoder.
  - Downstream: N = 1/2/4/8/16/all labeled cells, compared against dq/gbmw/ridgew and the scratch/tssl ablations.
  - Kernels: pinn4soh-fewshot-small (corpus = our 4 sources) is running; the full run waits for the BatteryLife curves (pinn4soh-batterylife-extract).
- Kalman fusion on HUST/MIT (`results/fusion_hm`; RMSE ×1e-3):
  - HUST, partial estimates alone: 12–31.
  - HUST, full-charge check every 10 cycles carried forward (locf): 1.44; with its trend (locf-trend): 0.89; Kalman filter (kf): 0.83–0.87.
  - HUST, check every 100 cycles: kf beats locf-trend in 3 of the 4 windows (0.1V-mid 2.57 vs 3.95, 0.2V-low 2.81 vs 3.95, 0.2V-mid 2.70 vs 3.95) and loses at 0.1V-high (4.46 vs 3.95).
  - MIT: the full-charge check is useless (locf 40), because the CC charge ends before CV and qc is not a proxy there. The validation-based selector falls back to partial / kf-nobias.
- Partial windows on HUST/MIT (`results/partial_hm`, 5 seeds), compared with gbmw over 12 windows per dataset (95% bootstrap CI):
  - dq is worse in 9/12 windows on both datasets, so in-window shape matters beyond charge.
  - wcnn and wtrans are never significantly better; they are significantly worse in 1–4 windows.
  - gbmh (history) is better in 5/12 windows on MIT and 1/12 on HUST.
  - Best windows are at the high-voltage end: HUST 0.2–0.3 V high ≈ 7.6e-3; MIT 0.1–0.3 V high ≈ 10e-3.
  - So the XJTU/TJU conclusion holds on all 4 datasets: no deep model beats window-specific GB.
- BatteryLife extraction (kernel pinn4soh-batterylife-extract, output bl_curves.zip 288 MB, attached to GPU kernels via KERNEL_SOURCES):
  - 12 Li-ion datasets with usable full-SOC cells: CALCE 13, HNEI 14, HUST 77, ISU_ILCC 59, MATR 168, MICH 40, MICH_EXP 11, SDU 86, Stanford 41, Stanford_2 181, Tongji 126, UL_PUR 10.
  - Plus ZN-coin 140, which is excluded as non-Li-ion.
  - Failed or empty: CALB, SNL and XJTU failed to download (FileNotFoundError); RWTH has no full-SOC cells.
  - **Label proxy holds everywhere:** the within-cell correlation between full-grid charge and SOH has a median of 0.94–1.00 in all 12 datasets.
  - CCP corpus per target, leave-source-out (BL + our XJTU curves): XJTU 826 cells, TJU 747, HUST 796, MIT 705, ≈2×10^5 curves each.
  - Full runs: kernels pinn4soh-fewshot-a (XJTU, TJU) and pinn4soh-fewshot-b (HUST, MIT), 20k pretraining steps.
- **CCP results, XJTU + TJU** (`results/fewshot_a`; leave-source-out corpus of 747–826 cells; 20k steps, held-out completion loss 0.041 and still falling):
  - Mean RMSE ×100 over 5 groups × 12 windows, by number of labeled cells N:
    - gbmw: 3.15 / 2.25 / 1.47 / 1.05 / 0.90 (N = 1 / 2 / 4 / 8 / all).
    - ccp-probe: 3.46 / 3.64 / 1.67 / 1.19 / 1.09.
    - ccp-ft: 3.04 / 2.34 / 1.57 / 1.44 / 1.41.
    - scratch: 3.74 / 2.74 / 1.59 / 1.64 / 1.48.
  - Pretraining helps the network at N ≤ 2 (ccp-ft vs scratch −15–20%).
  - CCP beats GB significantly in some groups: TJU-1 N=1 (ccp-ft 0.52×), XJTU-3C N=2–4 (probe 0.78–0.82×), XJTU-R2.5 N=2 (probe 0.79×). It loses on XJTU-2C and TJU-0, and for N ≥ 8.
  - CCP is better for wide windows (0.3 V) and low/mid positions, worse at the high end.
  - ccp-lin (completed charge only) is poor (1.2–3.4× GB), so the completion is not precise enough to act as a proxy.
  - The fixed 800-step fine-tune saturates at ≈1.4 with many labels.
  - Next: hybrid ccp-gb (GB on window features + completed charge + 16 PCs of the embedding), kernel pinn4soh-fewshot-gb, reusing the checkpoints copied to `data/ckpt/`.
- **Hybrid ccp-gb, XJTU + TJU** (`results/fewshot_a_merged`):
  - Never meaningfully worse than gbmw: ratio 0.98–1.02, except TJU-0 N=2 at 1.11.
  - Better from N ≥ 4. Mean RMSE ×100: N=4 1.37 vs 1.47; N=8 0.94 vs 1.05; N=16 0.81 vs 0.89; all 0.80 vs 0.90.
  - Battery-level ratios at N ≥ 8: TJU-0 0.87–0.91, TJU-1 0.94–0.99, XJTU-3C 0.86–0.90, XJTU-R2.5 0.81–0.85 (N ≥ 4), XJTU-2C 0.98. Most p < 0.01.
  - No gain at N = 1–2.
  - Controls pending: rand-gb (random-init network) and tgt-gb (target-only completion pretraining); kernel pinn4soh-fewshot-ctl.
- **Pure CCP, HUST + MIT** (`results/fewshot_b`):
  - ccp-ft beats gbmw at N=2–4 on MIT (0.83–0.89) and at N=2 on HUST (0.90). gbmw wins with many labels.
  - Mean RMSE ×100 with all labels: gbmw 2.38, ccp-probe 2.50.
  - Hybrid and controls: kernel pinn4soh-fewshot-gb2.
- **Controls for ccp-gb, XJTU + TJU** (`results/fewshot_a_merged` = fewshot_a + _gb + _ctl):
  - Mean RMSE ×100 with all labels: gbmw 0.898, rand-gb 0.817, tgt-gb 0.808, ccp-gb 0.803.
  - Same order at N=8: 1.054 / 0.964 / 0.954 / 0.944.
  - ccp-gb / rand-gb: N ≤ 2 1.00; N=4–8 0.98 (p=1e-3); N ≥ 12 0.97 (p=4e-9). Per group: TJU-1 0.98 and XJTU-R2.5 0.975 significant; the other 3 groups are n.s.
  - ccp-gb / tgt-gb: 0.97–1.02.
  - **Verdict: most of the hybrid's ~10% gain over GB comes from adding nonlinear features of the window (PCA of a random-init transformer's embedding), not from pretraining.** Pretraining on ~800 external cells adds only 2–3%, and target-only completion pretraining does as well. The CCP-as-pretraining claim fails its control.
  - The 60k-step run (pinn4soh-fewshot-long-a/b) tests whether more precise completion changes this.

## 15. Stitched partial-charge memory (2026-10-17)
- Idea: field charges expose random voltage windows. Keep, per voltage bin, the latest dQ seen and its age, so the stitched curve approximates the full charge, which is a near-label. Scripts: `pcdvn/stitch.py`, `pcdvn/run_stitch.py`.
- Local pilot (random windows 0.1–0.3 V, 1 simulation; RMSE ×100), GB on the current window vs GB + stitched memory:
  - XJTU-2C 0.97→0.63, XJTU-3C 0.76→0.51, XJTU-R2.5 1.19→0.71
  - TJU-0 1.08→0.41, TJU-1 0.54→0.22
  - HUST 2.77→1.20, MIT 1.99→1.28
- History control (mean of the previous 10 windows): XJTU-2C 0.76 vs stitch 0.64; CALCE topup 1.89 vs 1.80.
- Prior work: Guo et al., Batteries 12(1) 10 (2026), splices EV charging segments into virtual full charges on one fleet, with no baselines. Do not claim "first stitching".
- Full runs: 16 groups (7 benchmark + 9 BatteryLife not duplicated) × 4 scenarios (random / narrow / topup / sparse) × 3 seeds. The kernels push via /tmp/push_stitch2.sh when Kaggle slots free; CPU slots are held by `pinn4soh-pikan-*` kernels that this session did not start.
- **CCP 60k steps, XJTU + TJU** (`results/fewshot_long_a`; merged view in `results/fewshot_all_a`):
  - Held-out completion loss improved from 0.041–0.048 at 20k steps to 0.032–0.034 at 60k.
  - Downstream is unchanged. Mean RMSE ×100 with all labels: L60-gb 0.788 vs ccp-gb 0.803 vs rand-gb 0.817; at N=8: 0.947 / 0.944 / 0.964.
  - L60-gb / ccp-gb ≈ 1.00 (n.s.); L60-gb / rand-gb 0.98–0.99.
  - Longer pretraining does not rescue CCP. It stays a controlled negative result: about 2% over random features.
- **Hybrid + controls, HUST + MIT** (`results/fewshot_b_merged`):
  - ccp-gb / gbmw: HUST 1.00 / 0.98 / 0.94 (N ≤ 2 / 4–8 / ≥ 16); MIT 1.04 / 0.98 / 0.99.
  - ccp-gb / rand-gb: HUST 0.97–1.00; MIT 0.99–1.03 (n.s.).
  - ccp-gb / tgt-gb: 0.99–1.02.
  - The CCP negative result holds on all 4 sources: external pretraining ≈ random-init features ≈ target-only pretraining.
- **Stitch full runs, topup + sparse** (`results/stitch`; 16 groups × 3 seeds, all training batteries labeled):
  - sparse: stitch / current = 0.39 (battery level, p=5e-80, 16/16 groups); stitch / hist = 0.67 (16/16).
  - topup: stitch / current = 0.59 (16/16); stitch / hist = 0.86 (13/16; hist ≈ stitch on XJTU-3C, XJTU-R2.5, ISU_ILCC).
  - Label-scarce, sparse, N=2: stitch-lin 3.21 (2 coefficients) beats stitch 3.63, hist 4.22 and current 4.64.
- Added the hist5 control (raw features of the last 5 windows) and a noisy scenario (1% gain error + 2% increment noise). Rerunning all 5 scenarios into `results/stitch2`.
- **Stitch random / narrow / noisy with the hist5 control** (`results/stitch2`; 16 groups × 3 seeds; battery-level ratio of stitch to each control, groups won in brackets):

  | Scenario | vs current | vs hist | vs hist5 |
  |---|---|---|---|
  | narrow | 0.43 (16/16) | 0.69 (16/16) | 0.54 (16/16) |
  | random | 0.49 (16/16) | 0.85 (15/16) | 0.65 (16/16) |
  | noisy | 0.52 (16/16) | 0.90 (11/16) | 0.70 (15/16) |

  - Label-scarce N=2: stitch-lin 2.75–2.81 vs current 4.29–4.44.
  - Under noise the latest-observation memory is noisy and the averaging hist control catches up.
  - Fix: per-increment EMA memory (stitch-ema). Smoke test, noisy XJTU-2C: 0.65 vs hist 0.81 vs stitch 0.83.
  - Rerunning all 5 scenarios into `results/stitch3`.
- **All 5 stitch scenarios with EMA** (`results/stitch3`, 240 runs):
  - stitch / current: 0.39–0.59 (16/16 in every scenario).
  - stitch / hist5: 0.54–0.78 (15–16/16).
  - stitch / hist: 0.67–0.86 (13–16/16) in the clean scenarios.
  - Noisy scenario: latest-observation memory 0.90 (11/16); EMA memory 0.90 (13/16). EMA lags on clean data (e.g. random: stitch-ema 1.21 vs stitch 1.09 ×1e-2).
  - Label-scarce N=2: stitch-lin best in every scenario (31–37% below current).
- Manuscript rewritten (2026-10-18): new title and abstract; sec:raw extended (13 datasets, tab:proxycorr); new sec:pretrain (CCP negative, tab:pretrain); new sec:stitch (method, tab:stitch, tab:stitchscarce, tab:stitchgroups); related work vs Zhang 2025, Guo 2026, Xu 2021, Xiong 2024. Several bib entries are marked "to be verified".

## 16. Real partial charges: NASA Randomized Battery Usage (2026-10-18)
- Data: `rawdata/nasa_rw` (1.07 GB archive, 28 cells RW1–RW28). Extraction: `rawcurves/extract_nasa_rw.py` → `data/nasa_rw`. Experiment: `pcdvn/stitch_nasa.py` → `results/stitch_nasa`.
- Setup: labels are the 2 A reference discharges; evaluation is leave-one-cell-out; voltage grids are label-free, per current level.
- topup (24 cells, charge to full at 2 A from a random start; mean RMSE ×1e-3):
  - thr 64.2, current 50.0, hist 44.7, stitch 36.5.
  - stitch / current = 0.73 (20/24 cells, p=7e-4); stitch / thr = 0.57 (22/24, p=2e-5); stitch / hist = 0.82 (14/24, p=0.15, n.s.).
  - stitch-lin fails (grid covers only the top 0.27 V; room temperature and 40 C are mixed).
- walk (RW9–12, random 5-minute charges at 0.75–4.5 A): no gain (ratio 1.00). Varying current shifts V by the ohmic drop, and only 3 training cells.
- Added to the manuscript (sec:stitch "Real partial charges", tab:stitchnasa) and to the Vietnamese version. Mentor package updated in `paper/mentor_2026-10-18/`.
- **IR-corrected stitching** (Kaggle run pinn4soh-stitch-nasa; CSVs recovered from the log into `results/stitch_nasa/`, raw log in `kaggle_log.txt`). R = causal running median of the ohmic jump (V_first − V_rest)/I over the previous 200 charges; rises ~0.08 → 0.13 Ω over life.
  - topup, mean RMSE ×1e-3: thr 62.8, current 49.4, hist 44.0, stitch 36.1, stitch-IR 35.3.
  - stitch-IR / current 0.71 (20/24, p=2e-4); / hist 0.80 (18/24, p=0.018); stitch-IR+R / current+R 0.74 (18/24, p=6e-4).
  - The gain is not just R.
  - walk: no gain with or without the correction (ratios 1.00–1.07).
  - Kaggle sklearn gives slightly different baselines than local (thr 62.8 vs 64.2); the manuscript uses the Kaggle run.

## 17. Rest-anchored stitching and a staleness model (2026-10-23)
- **Rest-anchored stitching** (`pcdvn/stitch_nasa_ocv.py`; extraction adds rest pairs in `rawcurves/extract_nasa_rw.py`; Kaggle kernel pinn4soh-stitch-ocv downloads the data itself via `rawcurves/fetch_nasa_rw.py`; results in `results/stitch_nasa_ocv`).
  - Method: every random-walk step lies between two rests (~1 s long). The pair (V_rest_before, V_rest_after, dq) is an increment of the charge curve between two current-free voltages. NNLS with a smoothness penalty over the last 1,000 pairs (causal) gives a density per voltage bin.
  - walk (4 cells, varying current): RA 4.81 vs current 7.08, hist 6.85, stitch-IR 7.32 (×1e-2). Ratios 0.68 / 0.70, 4/4 cells; ocv-lin 4.60.
  - topup (24 cells): RA 3.39 vs current 4.94 (0.69, 22/24, p=8e-7); vs hist 0.77 (19/24, p=0.002); vs stitch-IR 0.96 (n.s.); RA+R vs current+R 0.72 (22/24).
  - Caveat: rests last ~1 s, so the anchors are current-free but not equilibrium voltages.
- **Staleness model** (`pcdvn/stitch_theory.py`, `results/stitch_theory/theory.csv`; 16 groups × 5 scenarios × 3 seeds, test batteries re-simulated with the same seeds).
  - Bias of the stitched charge tracks fade × charge-weighted memory age: Pearson r=0.80 over 80 cells; slope ≈0.5, because a bin's age is that of its oldest increment.
  - The bias is <1% of nominal except in one sparse group.
  - The gain over the history average grows with memory age (Spearman ρ=−0.48, p=7e-6).
  - The analytic coupon-collector age gets the ordering right but is 2–4× too small (edge effects, oldest-increment definition), so it is not claimed.
- Manuscripts updated: "Why and when stitching works" (fig:stitchtheory, tab:stitchtheory), rest-anchored paragraph, tab:stitchnasa with RA columns; abstract, highlights, intro, conclusion and limitations updated in all versions.
- Corrections after the verification pass (2026-10-23):
  - Bias < 1% in 76/80 cells; the 4 exceptions are sparse groups, up to 3.6%.
  - Pearson r=0.80 is driven by MIT sparse (0.51 without it); Spearman is 0.62.
  - f×A is an upper bound that overestimates the bias ~3× (OLS slope 0.2), except in topup.
  - ρ=−0.48 holds only across scenarios, not within any scenario.
  - RA is not significantly better than IR on topup (p=0.62); ocv-lin does as well on walk (46.0).
  - Rests are mostly <1 s (median 0.2–0.8 s).
  - Headline gains are now stated relative to the last charge and to the history average.
  - Figure guide line changed to bias = f×A.

## 18. Circular labels in field EV data (go/no-go, 2026-10-27)

Hypothesis: in public field data the SOH/capacity label is computed on the charge the model reads, so accuracy against
that label rewards overlap with the label integral rather than health estimation. Code in `field/`; literature map in
`rawdata/field_label_litmap.md` (He et al. 2026 review names the risk; nobody has quantified it).

**Lab check with independent truth (NASA RW, 24 topup cells, 2 A charges; `field/nasa_proxy.py`, kernel
pinn4soh-field-nasa-proxy v1).** Proxy label = Ah charged 3.95–4.15 V on the same charge (EVBattery-style); truth =
reference capacity interpolated in time. 4,807 labeled charges, corr(proxy, truth) 0.86, proxy test–retest sigma
0.10 Ah on a mean of 0.57 Ah. Leave-one-cell-out GB, RMSE in % of the mean label:

| input | vs proxy (trained on proxy) | vs truth (proxy-trained, mapped) | vs truth (trained on truth) |
|---|---|---|---|
| formula (sum of in-window increments) | 0 | 4.86 | – |
| self_full (whole charge, contains window) | 2.35 | 4.95 | 3.36 |
| self_part (lower half of window) | 6.65 | 5.22 | 3.98 |
| prev (previous charge, disjoint) | 25.1 | 4.47 | 3.61 |
| stitch (previous charges, disjoint) | 24.9 | 4.80 | **3.31** |
| thr (throughput, time) | 34.4 | 5.79 | 5.26 |

Against the proxy, self_part beats stitch in 24/24 cells (p=1e-7, 4x lower error); against the true capacity the
advantage disappears (13/24, p=0.39) and, trained on the truth, stitch is lowest (self_part better in 8/24, p=0.14).
Window sensitivity run: kernel v2 (windows 3.90–4.10, 3.95–4.15, 4.00–4.18, 3.85–4.15).

**Changan one-vehicle sample (`field/changan_study.py`).** 1.19 M records, 0–66,300 km, 377 charges. Segments as in
the paper (wake-up after a >1 h record gap, SOC_s <= 60, forward to SOC 100; capacity = net Ah / (1 - SOC_s)) with BMS
SOC (OCV table withheld): 345 segments, 140 attached to a charge, 109 with the 3.90–4.05 V window. Labels: mean
124.7 Ah (nominal 155 Ah), test–retest sigma 9–10 Ah (~8%), and an increasing trend with mileage (+4.4 Ah per
10^4 km) — i.e. with the released information the label is dominated by SOC noise, larger than the paper's 2.83% MAPE.
One vehicle only: illustrative, not a test of the paper's (OCV-calibrated) labels.

**Window sensitivity (kernel v2).** Same design, four label windows. Against the proxy, self_part beats stitch in
every cell (23–24/23–24, p ~ 1e-7; 4.98–8.89% vs 18.7–26.0%). Against the true capacity, proxy-trained self_part is
never better than proxy-trained stitch (6–13 of 23–24 cells; worse at p ~ 0.05 for 3.90–4.10 and 4.00–4.18 V), and
truth-trained stitch beats truth-trained self_part in 15–17 cells (p 0.009–0.25). Truth-trained self_full (whole
charge) is as good as stitch (2.75–3.36 vs 2.96–3.38%), so the own charge carries real health information — the point is
that the proxy score inflates the overlapping inputs 3–5x and reverses the ranking.

| window (V) | n | corr(proxy,truth) | self_part vs proxy | stitch vs proxy | self_part vs truth (proxy-trained) | stitch vs truth (proxy-trained) |
|---|---|---|---|---|---|---|
| 3.90–4.10 | 3765 | 0.88 | 7.16 | 26.0 | 4.74 | 4.18 |
| 3.95–4.15 | 4807 | 0.86 | 6.65 | 24.9 | 5.22 | 4.80 |
| 4.00–4.18 | 5873 | 0.82 | 4.98 | 23.6 | 5.71 | 5.15 |
| 3.85–4.15 | 2491 | 0.89 | 8.89 | 18.7 | 4.42 | 4.14 |

**EVBattery (`field/evb_study.py`, kernel pinn4soh-field-evb).** 1.28 M snippets; labeled charges 26,977 / 15,816 /
1,239 (datasets 1/2/3; 100 / 83 / 8 cars). The label is constant within a charge. The circular hypothesis is NOT
supported on the released (anonymized) data: labeled snippets charge at a median 17 A (the label is defined at 35 A),
the in-snippet Ah/ΔSOC has zero correlation with the label (r = -0.002, dataset 1), and the own charge is no better than
the history of previous charges. Car-grouped 5-fold RMSE (Ah), dataset 1 / 2 / 3:
- snippet task (one snippet -> label), GB on increments + summary + mileage: 1.02 / 1.21 / 2.92 (random folds
  0.90 / 0.94 / 0.48 — random splits leak, 6x on dataset 3); published best 1.69 (LSTM) / 1.39 (XGBoost)
- mileage only: 1.14 / 1.45 / 1.71; global mean (label sd): 1.86 / 1.52 / 1.63
- charge level: self 0.91 / 0.92 / 1.75; hist (10 previous, disjoint) 0.91 / 0.89 / 1.61; stitch 0.93 / 1.05 / 1.71;
  prev 1.04 / 1.07 / 1.59; mileage 1.19 / 1.47 / 1.59
- carry (the car's previous label, no model): 0.79 / 0.55 / 0.98 — beats every estimator
- test–retest sigma between consecutive labeled charges: 0.52–0.57 / 0.35–0.38 / 0.56–0.83
So published EVBattery baselines barely beat a constant (1.69 vs 1.86) and lose to mileage alone; the labels are
strongly persistent within a car.

**Value of charging data beyond mileage and the previous label (`field/evb_value.py`, kernel pinn4soh-field-evb-value).**
Labeled charges that have a previous label in the car; car-grouped GB RMSE (Ah), datasets 1 / 2 / 3:
mileage 1.19 / 1.47 / 1.58 | carry raw 0.79 / 0.55 / 0.98 | carry model 0.75 / 0.57 / 1.23 | self 0.90 / 0.93 / 1.77 |
hist 0.91 / 0.89 / 1.57 | carry+self 0.68 / 0.54 / 1.32 | carry+hist 0.72 / 0.55 / 1.28.
The own charge adds 9% / 5% over the previous label on datasets 1 / 2 (none on dataset 3, 8 cars); disjoint history
adds 4% / 3%. Without independent truth we cannot tell whether that extra comes from health or from what the charge
shares with its label.

**CORRECTION after independent verification (same night).** The EVBattery statement "circular hypothesis NOT
supported" above is wrong. The r = -0.002 used the wrong feature (full-pack Ah/ΔSOC over ~4% SOC per snippet, very
noisy), and the in-script reconstruction needed full window coverage, which the anonymized voltages almost never
reach. Recomputing each labeled charge's own Ah in 3.77–4.05 V from its snippet increments, scaled by window coverage
(>= 75%; `field/evb_formula.py`, local pandas, seconds), datasets 1 / 2 / 3:
- r(label, recomputed) 0.81 / 0.78 / 0.48; median label/recomputed 1.03 / 1.03 / 1.04 — the label is that charge's
  own in-window Ah (at ~17 A, despite the "35 A" in the paper)
- within-car detrended r with the label: own charge 0.45 / 0.38 / 0.14 vs previous charge 0.08 / 0.17 / 0.03 — the
  label's charge-to-charge fluctuation is shared with its own charge only
- two-parameter formula (fitted on training cars, 5 car folds): own charge 1.08 / 0.97 / 1.32 Ah, previous charge
  1.67 / 1.31 / 1.39 Ah; published best 1.69 (LSTM) / 1.39 (XGBoost); label sd 1.84 / 1.53 / 1.46; GB on the same charges:
  self 0.83 / 0.84 / 1.73, hist 0.87 / 0.85 / 1.58, mileage 1.16 / 1.44 / 1.56.
So a no-learning recomputation from the input beats the best published models by 30–36%, and the same formula on the
adjacent charge (capacity unchanged) is 35% / 26% worse: that gap is what the label shares with its own charge.
Also corrected: NASA `self_part` was the whole charge below the window midpoint (bins under the window included), not
half of the window; rerun with `self_below` (that input) and `self_half` (lower half of the window only). The NASA
rank change is "no better against truth", not a reversal (main window 13/24, p = 0.39). The "3–5x" proxy advantage is
2.1–4.7x. "Published best 1.39 (XGBoost)" for dataset 2 is correct (Lu et al. Table 3: RF 1.42, XGBoost 1.39, MLP 1.43,
GCNN 1.42, LSTM 1.41); the literature map quoted only the LSTM row. Changan: labels contained gross outliers (min -105 Ah) and Ah was clipped across record gaps; rerun
with gap-aware integration, a 50–250 Ah plausibility filter and a Theil–Sen trend.

**Changan rerun (kernel v3: gap-aware Ah, 50–250 Ah filter, Theil–Sen).** 345 segments, 38 dropped as implausible,
only 38 charge-only (driving discharge < 5%); 129 attached to a charge, 109/104 with the window (mean/max cell
voltage). Labels 83–151 Ah (mean 125, nominal 155), test–retest sigma 10.6 / 6.8 Ah (5–8%), Theil–Sen trend
+5.3 Ah per 10^4 km (95% CI 4.0–6.6), i.e. capacity rising with mileage: with the released information (BMS SOC, no OCV
table) the paper's labels cannot be reproduced; cause not established (SOC_s correlation only -0.13; temperature
+0.16 / +0.32). Shared-noise test inconclusive here: own vs previous Q_HI residual correlation -0.04 vs -0.06 (mean
voltage), 0.47 vs 0.41 (max voltage). One vehicle; not evidence about the paper's own labels.

**NASA rerun with a strict snippet (kernel v3).** `self_half` = increments of the lower half of the label window only.
RMSE % of the mean label; four windows (3.90–4.10 / 3.95–4.15 / 4.00–4.18 / 3.85–4.15):
- vs proxy, proxy-trained: self_half 8.15 / 7.94 / 5.41 / 8.97, stitch 26.0 / 24.9 / 23.6 / 18.7 — self_half better in
  every cell (24/24, 23/23; p = 1.2e-7 / 2.4e-7), 2.1–4.4x lower
- vs truth, proxy-trained: self_half 4.89 / 5.39 / 5.82 / 4.46, stitch 4.18 / 4.80 / 5.15 / 4.14 — self_half better in
  only 7 / 11 / 6 / 8 cells (p 0.018 / 0.14 / 0.016 / 0.34)
- vs truth, truth-trained: self_half 4.09 / 4.61 / 4.48 / 3.66, stitch 3.01 / 3.31 / 3.38 / 2.96 — stitch better in
  17–18 cells in every window (p 0.005 / 0.031 / 0.013 / 0.005)
So a snippet holding half of the label window looks 2–4x better than history against the label proxy and is
significantly worse than history against the true capacity. self_full (the whole charge) equals stitch vs truth
(13–14 cells, p 0.29–0.99).

**Same-row formula contrast and bootstrap CI (`field/evb_formula.py`, kernel pinn4soh-field-evb-formula v2).**
On charges whose preceding charge also covers the window (9,306 / 7,428 / 624): formula on the own charge 1.01 / 0.93 /
1.19 Ah vs on the preceding charge 1.67 / 1.31 / 1.39 Ah (label sd 1.79 / 1.48 / 1.32), median 242 / 199 / 221 km apart.
Detrended own - previous correlation difference, 95% vehicle bootstrap: 0.30–0.45 / 0.17–0.25 / 0.05–0.33.

**Sixteen lab groups (`field/lab_proxy.py`, kernel pinn4soh-field-lab-proxy v1; the final summary print crashed, CSV
complete; print fixed).** Field labeling simulated on full-charge lab data (random start, window 50–80% of grid), 3
seeds, clean / noisy (1% gain, 2% increment noise). Per group, mean over held-out cells and seeds:
- vs proxy: self_full beats stitch in 16/16 (median ratio 0.44 / 0.21, p = 3e-5); self_half beats stitch in 11 / 13 of
  16 (p 0.23 / 0.065; median ratio 0.87 / 0.53)
- vs true SOH, SOH-trained: stitch beats self_full in 13/16 (ratio 1.19 / 1.28, p 0.018 / 0.025) and self_half in 15/16
  (2.2 / 2.5x, p 0.0013 / 6e-5)
- proxy-trained mapped to SOH: all inputs ~equal (median ratio 1.00–1.03): corr(proxy, SOH) ranges -0.87 (XJTU 2C) to
  0.98 (TJU 1), so the fixed-window charge is an inconsistent health proxy in lab protocols and limits every
  proxy-trained model.
Reading: the rank reversal (best vs proxy, worse vs truth) holds for the whole own charge in 13/16 groups; the proxy
advantage of the half-window snippet needs label noise shared with the input (strong on NASA, weak on clean lab data).
Manuscript: `paper_field/main.tex` + `supplementary.tex` (Patterns format), verified against sources by an agent and
corrected (profile mean not sum, same-row contrast, Changan scope, 9%/5% baseline, softened claims).

**Denoised stitched memory (dstitch, `field/memory.py`; K = 20, H = 10 fixed a priori) — pre-set go/no-go: NO-GO.**
Threshold set before the runs: SOH-trained vs truth, dstitch beats both stitch and hist in >= 12/16 noisy and >= 8/16
clean lab groups, and beats stitch in >= 15/24 NASA cells.
- Lab (pinn4soh-field-lab-proxy, results/field_lab_proxy2): beats both in 9/16 noisy (FAIL), 8/16 clean (pass).
  Noisy: dstitch < stitch 13/16 (median ratio 0.905, p 0.021), < hist 11/16 (0.905, p 0.25). Clean: < stitch 8/16
  (0.998), < hist 13/16 (0.90, p 0.074). Mean RMSE noisy dstitch 1.26 / stitch 1.40 / hist 1.32 SOH points.
- NASA (pinn4soh-field-nasa-proxy, results/field_nasa_proxy4), dstitch < stitch: 12 / 14 / 10 / 13 of 24/24/24/23
  (FAIL in every window); < hist 13 / 16 / 15 / 13.
- EVBattery (pinn4soh-field-evb-value v2): dstitch 0.89 / 0.91 / 1.78 Ah vs hist 0.91 / 0.89 / 1.57; carry+dstitch
  0.71 / 0.58 / 1.35 vs carry+hist 0.72 / 0.55 / 1.28.
Reading: under lab label noise dstitch improves on single-reading stitch (~10%), but not consistently on the plain
history mean, and not on NASA or EVBattery. Not a method contribution; the paper stays an audit paper.

**Correction — noise-matched EVBattery comparison (found while drawing the figure).** The vehicle's preceding charge is
often unlabeled, and unlabeled charges' recomputed in-window Ah is much noisier (detrended sd 3.7 / 2.7 / 3.8 Ah vs
1.2 / 1.2 / 0.9 for the labeled own charge). Restricting to charges whose preceding charge is labeled too (comparable
noise, sd 1.1 vs 1.3), local check on charges_<ds>.csv:
- detrended r own / prev: 0.47 / 0.18, 0.37 / 0.28, 0.13 / 0.06; difference 0.29 (0.21–0.38) / 0.09 (0.05–0.12) /
  0.07 (0.04–0.23): still positive, smaller on datasets 2–3
- formula refit on those rows: own 0.89 / 0.90 / 1.30 vs preceding 0.95 / 0.92 / 1.32 Ah. The earlier 1.01 vs 1.67
  ("66% / 42% higher") came mostly from the preceding-charge formula being fitted on noisy unlabeled charges.
- carrying the previous label on the same rows: 0.63 / 0.41 / 1.00 Ah.
=> The EVBattery evidence of circularity is the label definition plus a modest shared-noise signal (clear on dataset 1);
the own-vs-adjacent formula gap is NOT evidence. The ranking-reversal evidence rests on NASA and the 16 lab groups.
Official numbers: evb_formula.py *_lab columns (kernel pinn4soh-field-figures v2).

## 19. Probabilistic stitching (kstitch) — go/no-go Stage 0 (thresholds fixed 2026-10-30, before any run)
- Motivation: research-gap report `reports/Khoảng trống nghiên cứu phương pháp SOH.md` (notes in `research_notes/`). Ranked direction 1: the 16-bin charge curve as a drifting latent state, partial charges as window-limited noisy observations (per-charge common gain error + increment noise), Kalman filter, parameters fitted by innovation likelihood on unlabeled training charges. Closest prior work: Zheng et al. AE 2019 / Lai et al. Energy 2021 (scalar capacity EKF), Guo et al. 2025 (deterministic splicing), Cornejo et al. 2026 (static GP OCV), Plett 2011.
- Code: `pcdvn/kstitch.py` (reuses the random stream of `pcdvn/stitch.py`, so all stitch.py estimators are recomputed on identical simulated charges; adds dstitch, kscalar = Zheng/Lai-style scalar KF, kstitch, kstitch-nog = no gain term), `pcdvn/kstitch_analysis.py` (prints the verdict), `pcdvn/run_stitch.py --script kstitch.py`.
- Primary method fixed in advance: kstitch (5 parameters by innovation likelihood on ≤5 training batteries, GB on filtered bins + total + sds). Unit = group (mean over 3 seeds of bRMSE, all training batteries labeled, all cycles); ratio = geometric mean over the 16 groups; wins = groups.
- Pre-registered GO thresholds (all must hold):
  - (a) noisy: kstitch / hist ≤ 0.89 and kstitch beats both stitch and hist in ≥ 12/16 groups.
  - (b) random, narrow, topup, sparse: kstitch / stitch ≤ 1.02 in each; kstitch beats hist in ≥ 13/16 groups (random).
  - (c) novelty: noisy kstitch / kscalar ≤ 0.95 and better in ≥ 11/16 groups. If (c) fails, no "curve latent" claim.
  - (d) noisy: conformal 90% coverage within [0.85, 0.95] in ≥ 12/16 groups (raw coverage reported too).
  - Stage −1 (informational for direction 2): 2 SVD components explain ≥ 95% of within-cell change of the binned true curve in ≥ 12/16 groups.
- If (a) fails: stop direction 1 and record the negative result. Stage 1 (NASA RW: beat rest-anchored in ≥ 15/24 cells and hist in ≥ 18/24, Wilcoxon vs RA p < 0.05) only after a GO.
- Procedure fixes after an independent code review (2026-10-30, before any full run; thresholds unchanged): analysis crash (`t.hist` = pandas method), bounded Nelder-Mead with equal log-steps (rho was barely moving), kscalar gets its own start (share sd 0.02) and drops the aliased gain parameter, Cholesky likelihood, conformal quantile `method='higher'` (approximate, CV+-style), completeness check (16 groups × 3 seeds in all 5 scenarios, else no GO). The kstitch prior = mean of the training batteries' first 10 charges, i.e. a nominal fresh-cell curve (stated as such).
- **Outcome (2026-10-30, 240/240 runs on Kaggle CPU, results in `results/kstitch/`, verdict in `results/kstitch/analysis.txt`; independent verifier recomputed every number from the raw CSVs): NO-GO.** Code timestamps (04:39 UTC) predate the first result file (04:52 UTC); baselines current/hist/stitch/stitch-ema are bit-identical to `results/stitch3`.
  - (a) FAIL: noisy kstitch / hist 0.848 (passes ≤ 0.89) but beats both stitch and hist in the same group in only 9/16 (stitch alone 12/16, hist alone 13/16; per seed 12, 11, 10). The joint reading was the one coded before the runs and is kept. Losing groups: HUST, MIT, XJTU-3C, MICH_EXP (to stitch); XJTU-R2.5, MICH, UL_PUR (to hist).
  - (b) PASS: kstitch / stitch 0.969 random, 0.960 narrow, 0.934 topup, 0.969 sparse; random beats hist 16/16.
  - (c) PASS: noisy kstitch / kscalar 0.693, 16/16 (the curve state beats a Zheng/Lai-style scalar capacity KF clearly).
  - (d) FAIL: conformal coverage in [0.85, 0.95] in 8/16 (3 below, 5 above; pooled mean 0.920). Six groups have only 2 test batteries, so per-group coverage is noisy. Raw ±1.645 sd intervals cover badly (in band 3/16; MIT 0.03), so the filter's own sd is not calibrated.
  - Battery level, noisy: kstitch / hist 0.846 (p 6e-43), / stitch 0.944 (p 1e-11), / stitch-ema 0.941 (p 0.02), / dstitch 0.999 (p 0.71). In the noisy scenario kstitch is no better than dstitch (which itself failed §Round 10); in the clean scenarios it is 2–11 % better than dstitch.
  - Caveats: 189/240 kstitch fits hit the 80-iteration cap (success=False); 51/240 had a parameter on a bound (mostly sigma_e at 0.2). Fit quality is approximate.
  - Stage −1: 2 SVD components ≥ 95 % in 9/16 → direction 2 (low-rank curve state) dropped.
  - Per the pre-registration, direction 1 stops here as a NO-GO; Stage 1 (NASA) is not run. Usable facts: curve-state filtering beats scalar capacity filtering by ~30 % and is never worse than stitch on clean data, but its gain over simple history/stitch baselines under noise is not consistent across groups.

## 20. Direction 3 — half-cell physics as the observation operator: Stage A feasibility (thresholds fixed 2026-10-30, before any run)
- Idea: a CC charge curve on the voltage grid is V(q) = U_p(x_p0 − q/C_p) − U_n(x_n0 + q/C_n) + η0 + η1·q (half-cell OCPs from PyBaMM parameter sets; η = lumped overpotential). Resistance growth shifts the curve up and truncates the CC charge faster than capacity fades (HUST cell 1-1: CC charge on the grid 1.055 → 0.613 while SOH 1.068 → 0.854), so the CC charge total is not the label; the physics fit separates the shift (η) from capacity (C_p, C_n, x offsets = LAM/LLI) and gives a label-free capacity C_phys = OCV charge between the grid ends with η = 0. Stage A tests this on FULL CC curves (upper bound); Stage B (partial windows, EKF over the physical state) only after a GO.
- Code: `pcdvn/physfit.py` (all 16 groups, cycles strided by 5; OCP pair per group chosen among Prada2013, Mohtat2020, Chen2020, NCA_Kim2011, Marquis2019, Ecker2015 by the median cycle-0 fit error of the TRAINING batteries only, no labels).
- Estimators (linear map SOH ≈ a·F + b fitted on labeled training batteries; n = 2 labeled batteries, 5 draws shared by all F; n = all for reference): F = qtot (CC charge on the grid), tmpl (control without physics: q_k(V) ≈ s·q_0(V − Δ) on the battery's own first curve, F = s·q_0 total), phys (C_phys). Reported too: ratio estimators SOH_first·F_k/F_first (one label per test battery), GB on 16 binned increments + t.
- Unit = group (bRMSE over test batteries); ratio = geometric mean over groups; wins strict.
- Pre-registered GO thresholds (all must hold):
  - A1: median V-RMSE of the physics fit over test-battery curves ≤ 20 mV in ≥ 11/16 groups.
  - A2: phys-lin / qtot-lin (n = 2) ≤ 0.85 and better in ≥ 11/16 groups.
  - A3: phys-lin / tmpl-lin (n = 2) ≤ 0.95 and better in ≥ 9/16 groups (physics must beat a self-template shift).
  - If A2 fails: drop direction 3. If A2 holds and A3 fails: no physics claim (the template shift explains the gain).
- Procedure fixes after an independent code review (2026-10-30, before any full run; thresholds unchanged): n = 2 draws sampled row indices instead of batteries (critical); the template control now extrapolates q_0 linearly below the grid and re-references at the lower grid end (otherwise a shifted template lost the charge below v0 and A3 would be easier to pass); warm starts rescaled to the cycle's charge with a cold-start fallback; capacity clamping logged; NaN-robust first curve; ratio anchor = first row of each test battery; physical limits x_p0 = 1, x_n0 = 0 not counted as bound hits.
- **Outcome (2026-10-30, 16/16 groups on Kaggle CPU, `results/physfit/`, verdict `results/physfit/analysis.txt`; independent verifier recomputed it): NO-GO.** A1 PASS (fit ≤ 20 mV in 14/16; MIT 46.6, MICH_EXP 23.8 fail). A2 FAIL: phys-lin / qtot-lin 2.352, better in 1/16. A3 FAIL: phys-lin / tmpl-lin 2.022, 1/16. Even with an oracle per-battery offset, phys loses to qtot in 15/16 (GM 2.46×); ratio estimators (one label per test battery): phys beats qtot in 8/16 (GM 0.97).
  - Mechanism: C_phys is almost perfectly anti-correlated with the fitted η0 within a battery (median r −0.96 to −1.00 in 11/16 groups); η0 absorbs the mismatch between the surrogate PyBaMM OCPs and the real cells (means +364 to +594 mV in TJU-1, CALCE, SDU, XJTU-3C; ≈ −200 mV in HUST, MIT). A good V(q) fit (1–10 mV) does not identify capacity: several (η0, x offsets, C) combinations fit equally. Where η0 is small (Stanford, MICH, UL_PUR, HNEI) phys only ties qtot.
  - Informational: the self-template shift (tmpl) does not beat qtot either (n = 2: 1.163, 6/16); qtot-lin beats GB at n = 2 (0.894, 8/16).
  - Direction 3 stops in this form (generic OCPs + lumped overpotential). A cell-specific OCP (half-cell measurements) would be a new experiment, not available in public lab data.

## 21. Real data (KIT, Luh & Blank 2024): condition-robust capacity from operational charges — Stage K0 (thresholds fixed 2026-11-05, before extraction finished and before any label was looked at)
- Data: KIT NMC/C-SiO 18650 (LG HG2, 3.0 Ah), RADAR4KIT DOI 10.35097/1947, CC BY 4.0; fetched on Kaggle (`rawcurves/kit_fetch.py`, kernel pinn4soh-kit-fetch), extracted by `rawcurves/kit_extract.py`. Cyclic (48 conditions: 0/10/25/40 °C × 3 SoC windows × 4 C-rate pairs) and profile (WLTP, 12 conditions) cells, 3 per condition; calendar cells unused. Labels: check-up (CU) capacity, 1/3 C at 25 °C, every ~3 weeks (independent of the operational charges). Inputs only raw V, I, T of operational charges (cyc_condition 1); cycler-derived cap_aged_est / soh_cap / soc_est are label-derived and excluded; CU charges are excluded as inputs.
- Sample = (cell, CU j ≥ 1): input = the last regular charge ending ≤ 7 days before the CU; label = CU capacity / 3.0. Cells need ≥ 3 CUs.
- Features: CC-phase charge in 9 bins of 50 mV over 3.60–4.05 V (NaN outside the charge), + cell temperature, CC current, CC charge. raw = measured voltage; irc = IR-corrected voltage V − I_cc·R30, R30 = (V 30 s into the charge − rest voltage)/I_cc measured on the same charge (label-free).
- Estimators: raw-GB, irc-GB (irc also gets R30 as a feature), raw-ridge, irc-ridge; carry (previous CU, reference only).
- Splits: S1 leave-one-temperature-out (4 folds), S2 leave-one-charge-rate-out (1/3, 1, 5/3 C; 3 folds), S3 5-fold by cell (in distribution). Metric: per-cell RMSE of SOH ×100, mean over test cells of a fold; ratio = geometric mean over folds.
- Pre-registered thresholds:
  - G0 (the problem exists): raw-GB S1 mean RMSE ≥ 1.3 × raw-GB S3 mean RMSE; otherwise condition shift is not a problem on KIT and the direction stops.
  - G1 (primary): S1 irc-GB / raw-GB ≤ 0.85, better in ≥ 3/4 folds, cell-level Wilcoxon (all S1 test cells) p < 0.05.
  - G2: S2 irc-GB / raw-GB ≤ 0.90, better in ≥ 2/3 folds.
  - G3 (no in-distribution loss): S3 irc-GB / raw-GB ≤ 1.05.
  - GO = G0–G3 all hold. If G1 fails: IR correction from the charge onset does not fix condition shift; stop this variant and record.
  - Clarification before any label/result was seen: the charge-rate folds of S2 use the measured CC current (1 A ≈ 1/3 C, 3 A ≈ 1 C, 5 A ≈ 5/3 C), because profile cells have age_chg_rate = 0 in the EOC table.
- Procedure fixes after an independent code review (2026-11-05, before the extraction finished and before any label was used; thresholds unchanged): CC current from 30 s–5 min into the charge and CC-end search from the second sample (the first 30 s window mean can be partly at rest); rest detection = ≥ 1 rest sample before the charge (rest length saved); empty-safe npz and per-cell try/except; extraction re-run in kernel pinn4soh-kit-extract2. kit_k0: cells whose clock offset differs from the global mode by > 300 s are dropped, samples whose charge temperature differs from the chamber temperature by > 8 °C are dropped (guards against a mis-assigned 25 °C check-up charge), fold counts asserted (S1 4, S2 3, S3 5), and a pre-flight table of finite R30 / irc / raw bins by temperature × cell type is printed before the verdict. G0 uses the mean over all test cells (pooled), the same cells in S1 and S3. Known deviation: R30 is the first sample ≥ 30 s after the charge start, i.e. a 30–60 s window mean on 30 s logs (cyclic) and ≈ 30 s on 2 s logs (profile); the Wilcoxon test is two-sided and also requires a negative median difference.
- **Outcome (2026-11-05; extraction pinn4soh-kit-extract2: 180 cells, one clock offset, R30 finite 100 %; analysis pinn4soh-kit-k0: 2133 samples, 177 cells; independent verifier reproduced every number, no leakage found): NO-GO overall, primary gate passed.**
  - G0 PASS: raw-GB S1 4.41 vs S3 2.13 (×2.07): condition shift is real on KIT.
  - G1 PASS: S1 irc-GB / raw-GB 0.760, better in 4/4 temperature folds (T0 4.64 vs 5.34, T10 2.92 vs 4.13, T25 3.27 vs 4.16, T40 2.79 vs 4.04), Wilcoxon p 5.7e-8 (177 cells; overstated by 3 replicates per condition).
  - G2 FAIL: S2 irc-GB / raw-GB 1.181, better only in the interpolating 3 A fold; the 1 A and 5 A folds extrapolate in the held-out current (R5 7.59 vs 4.93). Informational, not counted: irc-ridge / raw-GB 0.808 on S2 (but 1.47 on S3).
  - G3 PASS: S3 1.007.
  - Caveats (verifier): the S1 gain comes from cyclic cells (T0 profile cells: irc 5.18 vs raw 3.18, n = 9); irc bins are finite in 55–79 % vs raw 99 % (the IR shift pushes the top bins out of the charge) and the NaN pattern depends on the condition, a possible confound GB can exploit; S2 folds unbalanced (96/36/45 cells).
  - Reading: IR-correcting an operational charge with its own onset resistance makes GB robust to unseen temperatures but not to unseen charge rates. Not a general condition-robustness claim yet.

## 22. KIT Stage K1 — whole-charge IR correction, condition-free inputs (fixed 2026-11-05, after K0, before re-extraction)
- Motivation from K0 (inputs only, no labels): the CC phase almost vanishes at 5 A and 0–10 °C (IR-corrected CC data end below ~3.5 V), so CC-only bins are NaN in a condition-dependent pattern (a confound), and GB cannot extrapolate in i_cc / q_cc to an unseen current.
- Change: apply the correction to the whole charge, CC and CV, V_c(t) = V(t) − I(t)·R30 (in CV the current decays, so V_c rises towards 4.2 V); charge on the 10 mV grid of V_c (`q_ircw`, re-extraction pinn4soh-kit-extract3). Window rule fixed now: the widest window with 50 mV-aligned ends in which ≥ 95 % of the input charges of EVERY temperature × rate group are finite; 50 mV bins inside it.
- K1-main = GB on the whole-charge IR-corrected bins + R30 only (no temperature, current or CC charge). Arms also reported: K1-ridge (same features), K0 irc-GB, raw-GB (comparator, as in K0). Same samples, splits and metric as §21.
- Thresholds (K1-main vs raw-GB): H1 S1 ≤ 0.85 and better in ≥ 3/4 folds; H2 S2 ≤ 0.90 and better in ≥ 2/3 folds; H3 S3 ≤ 1.05; H0 the window rule yields ≥ 4 bins. GO = all. KIT is reused (K0 was looked at), so a GO here is provisional: a confirmation on a second real dataset with thresholds fixed before its download is required before any method claim.
- **Outcome (2026-11-08, kernel pinn4soh-kit-k1, same 2133 samples / 177 cells): NO-GO.** Window w3.40–3.95 V (11 bins; coverage ≥ 0.96 in every group, K1 features finite ≥ 99.5 %).
  - H0 PASS (11 bins). H1 PASS: S1 k1-GB / raw-GB 0.806, better in 3/4 (T0 5.51 vs 5.34 worse; T10 3.20 vs 4.13, T25 2.42 vs 4.16, T40 3.69 vs 4.04).
  - H2 FAIL: S2 1.218, 1/3 (R1 5.82 vs 5.63, R3 4.46 vs 5.40, R5 10.43 vs 4.93). H3 FAIL: S3 1.274, 1/5 (dropping temperature / current / CC charge costs in-distribution accuracy).
  - Informational: k1-GB / irc-GB 1.061 (S1), 1.031 (S2), 1.266 (S3); k1-ridge / raw-GB 1.27 / 1.34 / 2.33. S1 by cell type: profile cells now gain (3.76 vs 4.54) but cyclic gain is smaller than K0 irc (3.67 vs 3.10).
  - Reading: the whole-charge correction removes the NaN confound and helps profile cells, but an unseen 5 A charge still breaks every absolute-feature estimator (ohmic R30 does not remove the rate-dependent diffusion polarization). Absolute curve features cannot transfer to an unseen current; next stage removes the condition by self-referencing (§23).


## 23. KIT Stage K2 — self-referenced, IR-compensated partial charge (fixed 2026-11-09, after K1, before any K2 run)
- Idea: absolute curve features carry the operating condition (K0/K1: unseen 5 A breaks every absolute estimator). Each cell is referenced to its own first regular charge after its BOL check-up (CU0), so the condition offset cancels: inputs are changes relative to that reference, the target is the capacity relative to CU0 (C0 is a BOL measurement, label-free afterwards; in the field it is the nominal / BOL capacity).
- Reference charge: the first regular (cyc_condition 1) charge starting after CU0 and ending ≤ 7 days after it; cells without one are dropped from ALL arms (same samples everywhere). Same temperature guard (|T − T_set| ≤ 8 °C).
- Window: the K1 rule recomputed on inputs and references together (whole-charge IR-corrected curve q_ircw, 50 mV points). Q_win = q(V_hi) − q(V_lo).
- Arms (prediction of SOH = C/3.0; all except raw-GB use C0):
  - anchor: C0 (no fade; floor any method must beat).
  - ratio (training-free): C0 · Q_win,j / Q_win,ref.
  - raw-GB-a (comparator): GB on the K0 raw features (bins + temperature, current, CC charge), target C/C0.
  - **K2-main: ridge** on ρ = Q_win,j/Q_win,ref − 1, the relative bin changes (q_bin,j − q_bin,ref)/Q_win,ref, and ΔR30 = R30_j − R30_ref; target C/C0 − 1. No temperature / current / absolute-curve features.
  - k2-GB (same features), raw-GB (K0 comparator without C0): informational.
- Same samples (minus cells without a reference), splits S1/S2/S3 and per-cell RMSE metric as §21.
- Thresholds (K2-main vs raw-GB-a): J1 S1 ≤ 0.85 and better in ≥ 3/4 folds; J2 S2 ≤ 0.90 and better in ≥ 2/3; J3 S3 ≤ 1.05; J4 K2-main / anchor ≤ 0.80 in each of S1, S2, S3 (it must track fade, not just C0). GO = J1–J4. KIT reused → a GO is provisional until confirmed on a second real dataset with thresholds fixed before its download.
- **Outcome (2026-11-09, kernel pinn4soh-kit-k2; 177/177 cells have a reference charge, median 1.85 days after CU0; 2133 samples): NO-GO, clear.**
  - The window rule over inputs + references collapsed to 3.85–3.95 V (2 bins): reference charges (fresh cells) are covered less at low voltage (min group coverage 0.91–0.94 below 3.85 V); 295 samples have NaN ρ.
  - J1 S1 k2-ridge / raw-GB-a 1.886 (0/4); J2 S2 1.946 (0/3); J3 S3 3.889 (0/5); J4 PASS (vs anchor 0.44 / 0.53 / 0.44).
  - The training-free ratio does not track capacity at all (ratio / anchor 1.07, 1.10, 1.06): the IR-compensated charge in a fixed voltage window does not shrink in proportion to capacity (fade is not uniform in voltage; anchor RMSE ≈ 19, i.e. large fade). raw-GB-a ≈ raw-GB (C0 adds nothing).
  - Reading: self-referencing on a narrow window throws away the information that absolute features keep; not a fix. KIT so far: the only replicated positive effect is IR compensation under unseen temperature (K0 0.760 4/4, K1 0.806 3/4); unseen charge rate fails for every variant.

## 24. Confirmation of the KIT temperature result on NASA Randomized Walk — Stage N1 (fixed 2026-11-09, before any N1 run; NASA labels not looked at for this question)
- Claim under test (from K0 G1 / K1 H1): IR-compensating an operational charge with its own onset resistance makes a learned capacity estimator robust to an unseen ambient temperature.
- Data: NASA Randomized Battery Usage (data/nasa_rw, rawcurves/extract_nasa_rw.py). Cells whose field charges are 2 A charges to full after random-walk discharge: room temperature RW1–8, RW13–20 (16 cells), 40 °C RW21–28 (8 cells). RW9–12 (random-walk charging, room only) excluded. Labels: 2 A reference discharge capacity / 2.1 Ah, every 1500 random-walk steps; reference charges/discharges never used as inputs.
- Sample = reference j (all j): input = the last field charge starting before the reference and ≤ 3 days before it, with a rest voltage before it. R = (V_first − V_rest)/I on that same charge (label-free).
- Features exactly as K0 (no temperature feature here — not in the extracted data — for both arms): raw = CC charge in 9 bins of 50 mV over 3.60–4.05 V of the measured voltage + current, CC charge, start voltage; irc = same bins on V − I·R + R. HistGB (max_iter 300, seed 0), sample weight 1/(samples per cell).
- Splits: S1 leave-one-temperature-out (2 folds: room, 40 °C); S3 4-fold by cell (seeded permutation). Metric: per-cell RMSE of SOH ×100, mean over the test cells of a fold; ratio = geometric mean over folds.
- Thresholds: N0 raw-GB S1 / S3 ≥ 1.3 (condition shift present; if it fails the confirmation is uninformative, reported as such); N1 S1 irc-GB / raw-GB ≤ 0.85 and better in 2/2 folds; N2 S3 irc-GB / raw-GB ≤ 1.05. CONFIRMED = N0 ∧ N1 ∧ N2. Cell-level Wilcoxon reported, informational (24 cells).
- Caveat stated in advance: NASA RW was used in the earlier stitching paper (stitch-ir with a running resistance); this stage uses single-charge R, absolute bins, and a temperature split that was never run.
- Procedure fix (2026-11-09, after a crash, before any result or label was seen): the NASA field charges start high (inputs only: raw bins over 3.60–4.05 V finite in 25 % / 6 % of samples at room / 40 °C; one bin all-NaN → HistGB crash). Bins changed to 50 mV over 3.40–4.20 V (the CC range of these charges) for both arms; training columns that are all NaN are dropped. Thresholds unchanged.
- **Outcome (2026-11-09, local run — 301 samples, 23 cells: 15 room, 8 at 40 °C): NOT CONFIRMED.** N0 PASS (raw-GB S1/S3 2.03: shift present). N1 FAIL: S1 irc-GB / raw-GB 1.065, better in 1/2 (T25 10.42 vs 7.43 worse; T40 8.95 vs 11.07 better), cell Wilcoxon p 0.50. N2 FAIL: S3 1.209.
  - Post-hoc observation (not a test): the onset resistance barely differs between the NASA groups (median 103 vs 110 mΩ, room vs 40 °C, the hotter cells aged more), whereas on KIT it spans 137 / 109 / 76 / 64 mΩ at 0 / 10 / 25 / 40 °C. The NASA temperature shift is not a polarization shift, so IR compensation has nothing to remove there. A scoped claim ("IR compensation helps when the condition shift is a resistance shift") would need its own pre-registered test on new data; as it stands, the KIT temperature effect is a single-dataset result.

## 25. Aging extrapolation — Stage X (fixed 2026-11-09, before any run of this question)
- Gap: tree ensembles (the strong GB baseline) cannot predict below the lowest SOH seen in training; a fleet model trained on young cells must estimate older ones. Method under test (**hybrid**): linear backbone on the partial-charge curve (ridge on charge per voltage bin, a linear functional of Q(V), which extrapolates), plus GB on the backbone's training residuals (same features) for the in-range nonlinearity; prediction = ridge + GB residual.
- Data (5 datasets, inputs never include label proxies):
  - KIT (§21 K0 samples: operational partial charges, raw features = 9 bins + temperature, current, CC charge; independent check-up labels).
  - TJU, XJTU, HUST, MIT lab curves (data/curves, Q on a fixed 128-point voltage grid per dataset; label = discharge capacity SOH). To avoid the full-charge proxy, only the middle half of the grid (points 32–96) is used, as 8 bins of 8 points; no other feature. At most 200 cycles per cell (uniform stride, label-free).
- Split: 5-fold by cell (seeded). τ = pooled median SOH of the dataset. Training uses only training-cell samples with SOH ≥ τ. Test cells are scored separately on EXT (SOH < τ, extrapolation) and INT (SOH ≥ τ). Metric: per-cell RMSE ×100 over the subset, mean over test cells with ≥ 1 sample in the subset, geometric mean over folds.
- Arms: gb (HistGB, max_iter 300), ridge (median imputer + indicator, scaler, RidgeCV), hybrid (primary); weights 1/(samples per cell).
- Thresholds (D = 5 datasets): X0 the problem exists: EXT gb / INT gb ≥ 1.5 in ≥ 3/5; X1 EXT hybrid / gb ≤ 0.80 in ≥ 4/5; X2 EXT hybrid / ridge ≤ 1.00 in ≥ 4/5; X3 INT hybrid / gb ≤ 1.10 in ≥ 4/5; X4 INT hybrid / ridge ≤ 0.95 in ≥ 3/5. GO = X0–X4. If X0 fails, the direction stops; if only X4 fails, the claim reduces to "a linear curve model extrapolates" (no hybrid claim).
- **Outcome (2026-11-09, kernel pinn4soh-extrap-x): NO-GO (X1 fails).** EXT / INT RMSE ×100 (gb, hybrid, ridge): KIT 10.78 / 6.25 / 6.88 and 1.67 / 1.63 / 2.71; TJU 12.48 / 11.45 / 12.20 and 0.47 / 0.48 / 2.06; XJTU 11.80 / 10.84 / 10.33 and 1.23 / 1.22 / 1.56; HUST 7.44 / 6.89 / 8.51 and 0.92 / 0.93 / 1.48; MIT 5.97 / 6.00 / 6.46 and 0.80 / 0.97 / 0.95.
  - X0 PASS (GB loses 6–27× out of range). X1 FAIL: EXT hybrid/gb KIT 0.58, HUST 0.93, TJU 0.92, XJTU 0.92, MIT 1.00 (only 1/5 ≤ 0.80). X2 PASS (4/5; XJTU 1.05). X3 PASS (4/5; MIT 1.22). X4 PASS (4/5 ≤ 0.95; MIT 1.02).
  - Defects found after the run (verdict unaffected — the three lab datasets that fail X1 are not TJU): TJU cell ids use the file basename, which repeats across its three sub-datasets (130 files → 77 ids, merged cells); TJU / XJTU contain near-zero SOH labels (min 0.004 / 0.056, measurement glitches) that dominate EXT. Not re-run.
  - Reading: the hybrid never loses to GB out of range (4/5 better, MIT tie) and matches it in range (except MIT), but the gain is large only on KIT (operational partial charges, −42 %); on clean lab full-curve data it is ~8 %.

## 26. Combined estimator, confirmation on CMU eVTOL — Stage V (fixed 2026-11-10, before the eVTOL data were downloaded)
- Method (**irc-hybrid**, fixed now from the KIT results): features of one operational charge = CC charge in 50 mV bins of the IR-compensated voltage V − I_cc·R30 (R30 from the same charge: V 30 s into the charge minus the rest voltage before it, over I_cc) + R30 + cell temperature + CC current + CC charge (the K0 irc features); estimator = ridge backbone (median imputer + indicator, scaler, RidgeCV) + HistGB (max_iter 300) on the backbone's training residuals; weights 1/(samples per cell). Comparator = raw-GB (K0 raw features: same bins on the measured voltage + temperature, current, CC charge).
- Data: CMU eVTOL (Bills et al. 2023, DOI 10.1184/R1/14226830, CC BY 4.0), 22 VTC6 cells (3.0 Ah) with mission cycles (CC-CV charge from the post-mission state, rest, mission discharge) and a C/5 capacity test every ~50 cycles. Label = capacity of the C/5 discharge (∫|I|dt) / 3.0. Input = the last operational charge before the test that is neither directly before nor directly after a capacity-test discharge, ending ≤ 3 days before the test. Bins: 50 mV over 3.40–4.20 V; training columns that are all NaN are dropped (both arms). Extraction details (segment detection) may be fixed after a structure-only look at one cell (no capacities printed) and are recorded before the analysis runs.
- Splits: SX aging extrapolation (5-fold by cell; τ = pooled median label; training uses samples with SOH ≥ τ; held-out cells scored on SOH < τ); S3 in distribution (5-fold by cell, all samples); SC leave-condition-out over the non-baseline temperature cells (20 °C VAH09/25, 30 °C VAH10, 35 °C VAH30) and charge-rate cells (C/2 VAH06/24, 1.5C VAH16/20): one fold per group, trained on all other cells.
- Thresholds (irc-hybrid vs raw-GB; metric per-cell RMSE ×100, mean over test cells, geometric mean over folds): V1 (primary) SX ≤ 0.80; V2 S3 ≤ 1.05; V3 SC ≤ 0.90 and better in ≥ 3/5 condition folds. CONFIRMED = V1 ∧ V2; V3 decides whether the condition-robustness claim (temperature / rate) can be made. Informational: raw-hybrid, irc-GB, ridge arms; the same arms on KIT (development data, not confirmation).

## 27. Paper 1: stitching validated on KIT operational charges (fixed 2026-11-10, before any run)
- Purpose: answer review item 2 (Limitations (vii) outdated) and item 1 (thin real-data evidence) of research_notes/paper1/review_2026-11-10.md. Full pre-registration (samples, estimators thr/current/hist/stitch/stitch-ir/stitch-lin/kscalar, carry reference, splits, statistics over the 60 conditions, thresholds P0/H1/H2/H3/F/R and verdict rule): research_notes/paper1/kit_stitch_prereg.md; code pcdvn/kit_stitch.py. KIT labels were already seen in K0–K2 and X (disclosed).
- Procedure fix before any run (inputs only): the extraction grid of extract3 (3.40–4.15 V) cut away the low-voltage start of almost every charge, so a 3-cell smoke test found the memory extends the last charge in only 4.4 % of samples (P0 would fail, uninformative). As allowed by the pre-registration, the extraction is re-run once with only the stored grid widened to 2.60–4.19 V (rawcurves/kit_extract.py, kernel pinn4soh-kit-extract4); that run is the primary result. Thresholds unchanged.
- **Outcome KIT (2026-11-10, extract4 + kernel pinn4soh-kit-stitch, 14 min): VERDICT NULL** (P0 PASS: memory extends the last charge in 81 % of samples, extended fraction 0.067). Ratios = geometric mean over 60 conditions [cluster-bootstrap 95 % CI], wins / 60, sign p.
  - H1 FAIL: 5-fold stitch / hist 0.973 [0.898, 1.053], 33/60, p 0.52. H2 FAIL: stitch / current 0.927 [0.854, 0.999], 34/60. H3 PASS: stitch / kscalar 0.954. F PASS (low-variability conditions stitch / hist 1.008, no harm). R PASS: leave-temperature-out stitch / hist 0.920 [0.827, 1.004] (stitch-ir / hist 0.839 [0.762, 0.922], 42/60, p 0.003, informational). Leave-rate-out stitch / hist 0.978.
  - Strata: cyclic 0.956 (26/48), profile 1.045 (7/12). Spearman(window variability, log stitch/hist) −0.05 (p 0.71; expected negative — not supported).
  - Reading: KIT operational charges are wide (start ≲ 3.4 V, end 4.2 V), so the stitched memory adds ~7 % of the grid beyond the last charge; stitching neither helps nor harms against the 10-charge history. The real-data claim of stitching must be restricted to charges whose windows are narrow / varying (NASA topup).
- **Outcome NASA v2 (kernel pinn4soh-review-v2; topup 24 cells, training-only grids per fold; ratio of mean RMSE, wins / 24, sign p):** stitch / current 0.708 (20/24, p 0.0015); stitch / hist 0.805 (17/24, p 0.064); stitch-ir / hist 0.810 (19/24, p 0.007); RA (ocv) / current 0.650 (24/24); RA / hist 0.738 (20/24, p 0.0015); but RA / information-matched hist-w+pairs 0.968 (10/24, p 0.54) and RA / pairstat (simple statistics of the same rest pairs) 0.999 (8/24) — the rest-anchored gain comes from the rest-pair information, which simple pair statistics capture equally well. Transductive (group) grids give the same picture (stitch/current 0.730, RA/hist-w+pairs 1.002). Label SD within cells 0.115, mean-predictor RMSE 0.151. Walk (4 cells): nothing significant (all sign p ≥ 0.125).

## 28. Paper 1: stitching on shallow-cycling field data (rwth-home, Figgener et al. 2024) — pre-specified 2026-11-10, before any RWTH operational data was downloaded
- Full pre-specification: research_notes/paper1/rwth_stitch_prereg.md (amended once after a synthetic smoke test, before any data; disclosed there); structure notes research_notes/paper1/rwth_structure.md; code rawcurves/rwth_extract.py (kernel pinn4soh-rwth-extract), pcdvn/rwth_stitch.py (kernel pinn4soh-rwth-stitch).
- Labels are not released: capacity = full-power full discharge of each listed field capacity test, computed by a rule fixed in the pre-specification; test windows and their preparatory charges are excluded from all inputs; capacity relative to each system's first test. Primary set LMO/NMC: 11 systems, 29 later tests; LFP (6 systems, 13) secondary.
- Gates: sufficiency (≥ 6 systems, ≥ 12 samples); informativeness (inputs only: memory extends last-charge coverage by ≥ 20 % of the grid in ≥ 50 % of tests); H1 stitch / hist-w ≤ 0.85 with bootstrap CI upper < 1 and wins in ≥ 2/3 of systems; H2 stitch / current ≤ 0.80; R stitch / hist ≤ 0.95. POSITIVE = H1 ∧ H2 ∧ R; PARTIAL = H1 only; NULL = H1 fails.
- **Outcome (2026-11-10, kernels pinn4soh-rwth-extract → pinn4soh-rwth-stitch; results/rwth_stitch): NULL.** G0 PASS (P: 10 systems, 25 later tests; L: 5, 10; 6 tests invalid = not full power, 2 dropped by the 7-day recency filter). P0 PASS (share 0.786; last usable charge covers 44 % of the grid on average, memory extension 56 %). H1 FAIL: stitch/hist-w 1.383 [0.606, 3.336], 2/10, sign p 0.11. H2 PASS: stitch/current 0.329 [0.183, 0.569], 10/10, p 0.002. R FAIL: stitch/hist 1.294 [0.641, 2.863], 3/10. Reported: stitch-ir/hist-w-ir 0.835 [0.354, 1.519] 2/9 (does not meet H1 thresholds); stitch/kscalar 0.907; L stitch/current 0.951, stitch/hist-w 2.365.
- Absolute errors (mean over P systems, pp of first-test capacity): current 55.0, hist 20.5, hist-w 18.3, stitch 28.5, stitch-ir 19.9, kscalar 22.7, stitch-lin 7.8, hist-w-lin 6.3 vs time 3.6, thr 3.6, carry 5.2, no fade (ŷ=1, computed post hoc for scale) 7.1. Labels 0.77–1.02, mean drop 5.9 pp. In 17/25 tests at least one window estimator is off by > 30 pp, in 2/25 all five (e.g. ID 1 2019-07: every window estimator ≈ 0.07–0.11 vs label 0.96). Reading: per-increment charge in the field varies with non-ageing conditions (PV-driven current, pack voltage / n_series, housing temperature, BMS EOC/EOD updates) far more than with 6 pp of fade; not separated. No post-hoc variant tried.
- Paper: main_v2.tex §8.3 "Field data of home storage systems" + Table 9 (paper/tables/v2_rwth.tex), supplementary S14 Tables S21–S22; abstract, highlights, intro, contributions, limitations (vi), conclusion, data availability updated. Stitching's validated gain is now only relative to the last charge (NASA 0.71, KIT 0.93, field 0.33); against a history average only NASA-IR (exploratory) and simulation.
- Verifier (2026-11-10, independent): numbers and NULL verdict confirmed, no code bug. Post-hoc data finding: ID 1 from ~2018-04 to 2019-06 sweeps the whole grid with ~1/5 of the usual charge (daily throughput normal, ohmic jump 2–4x) → every window estimator ≈ 0.1 at its 2019-07 test; without ID 1 hist-w still 14.8 pp. ID 7: narrow NMC grid, current-dependent overpotential comparable to grid width (stitch-ir 0.995 vs label 1.022). Text fixes applied: lin maps are one-coefficient (anchored at no change), 0.83 not 0.84, disclosure wording ("before the operational data were downloaded"), conclusion hedged (compare against time trend and no change).

## 30. Paper 1: confirmation of the NASA stitching result on CMU eVTOL — inputs-only pre-flight (2026-11-10): UNINFORMATIVE, no labels computed
- Purpose: independent, untouched confirmation of the NASA topup result (stitch / current 0.71; exploratory stitch-ir / hist 0.81, p 0.007) on CMU eVTOL (Bills et al. 2023; 22 VTC6 cells, CC-CV charge from the post-mission state, C/5 capacity test every ~50 cycles). Unrelated to the abandoned §26 eVTOL question (irc-hybrid; never run on labels).
- Rule fixed before the run (task brief, P0 as in research_notes/paper1/rwth_stitch_prereg.md §7): stitching is testable only if, over the label-free sample candidates, the stitched memory covers >= 20 % of the voltage grid beyond the last charge in >= 50 % of samples; otherwise UNINFORMATIVE: stop, no labels, no pre-registration.
- Code: rawcurves/evtol_extract.py (label-free by default: tests stored as start times only; charges adjacent to a test kept only as time stamps), pcdvn/evtol_preflight.py (grids as stitch_nasa.make_grid, leave-one-cell-out from training cells' charges; raw and IR axis V − I_cc·R, R causal running median of the ohmic jump). Kernel pinn4soh-evtol-preflight (source pinn4soh-evtol-fetch). Output results/evtol_stitch/preflight_{cells,samples}.csv, preflight.json.
- Extraction (inputs only): 22 cells, 20,496 usable operational charges, 883 charges adjacent to a test excluded, 457 test discharges detected (start times only), 0 unclassified discharges. Sample candidates (test with a usable charge <= 7 days before; repeated tests deduplicated): 422 in 22 cells.
- **Outcome: UNINFORMATIVE.** P0 share 0.071 (raw) / 0.071 (IR); mean extension 0.024 / 0.036 of the grid; median 0. The memory adds anything at all in 29 % of samples (raw).
  - Leave-one-cell-out raw grid ≈ 3.75–4.19 V (88 increments). The last charge alone covers 91 % of the grid on average; the memory covers 93 %.
  - Every sample with extension >= 0.20 is in VAH12 (30/46 of its samples). VAH12 charges start at 3.84–3.91 V, above the pooled grid bottom, and some old charge's low-voltage increments stay in the memory for life, so this is one stale increment block, not window variability.
- Why: within each cell, the charge start voltage is a smooth monotone drift down over life. Spearman of start voltage vs charge index is −0.94 to −0.996 in every cell; the median step between consecutive charges is 1 mV; the median within-cell IQR is 47 mV and p90−p10 is 89 mV. The fixed mission energy discharges an ageing cell deeper, so each new charge starts lower and already covers every voltage an older charge covered. The stitched memory is (almost) the last charge.
- Consequence for paper 1: the eVTOL data cannot confirm or refute stitching. The NASA topup result stays unconfirmed. Of the public datasets tried, only NASA topup has charge-start windows that vary within a cell (KIT: P0 passed but extension 7 %, NULL; RWTH: NULL; eVTOL: fixed windows). No eVTOL capacity or label was computed, printed or looked at, so the data remain untouched for any later question.

## 29. Paper 1: self-calibrating stitching (label-free condition correction from overlapping charges) — developed on NASA / KIT, pre-registered on rwth-home 2026-11-10
- Idea: two charges of one battery close in time (ageing negligible) but at different current / temperature must hold the same charge between the same two equilibrium voltages; their disagreement identifies the condition-dependent distortion without labels. Model per battery: U = V − x(a + b|x|)·exp(k(25 − T)), x = I/C_nom; theta fitted causally (every 50 charges on the last 300 within 90 d) by minimising the pseudo-Huber log-ratio mismatch of the charge on the common corrected range of pairs (each charge with ≤ 20 predecessors within 7 d, overlap ≥ 15 mV, pair set fixed at the overlaps of the prior axis, lost overlaps penalised), ridge towards the stitch-IR axis (R·C_nom, 0, 0); fit skipped without condition diversity (C-rate IQR < 0.05 and T IQR < 3 K) → IR axis; k only if T varies. Memory, hist, hist-w and their references are then built on U by the unchanged rules. Code: pcdvn/selfcal.py (core + synthetic test), pcdvn/nasa_selfcal.py, pcdvn/kit_selfcal.py, pcdvn/rwth_selfcal.py (existing scripts imported, not modified).
- Label-free development decisions (NASA RW9, labels not used): (i) a mean over only the valid pairs is degenerate (the fit removes difficult overlaps) → fixed pair set + miss penalty; (ii) a first-order RC term (polarisation from zero at the charge start) gave no consistent out-of-sample gain on a fixed pair set → static model kept. On the walk cells pairs at the SAME current disagree by median |log ratio| 0.79, falling with the excluded start transient (0.17 after 120 s): their distortion is dynamic (polarisation carried over sub-second rests), not correctable by a static eta.
- Development results (labels seen; kernels pinn4soh-selfcal-nasa, pinn4soh-selfcal-kit; results/nasa_selfcal, results/kit_selfcal). KIT (5-fold by cell): fit skipped in 168/177 cells (one current per cell, climate chamber), so sc ≈ running-IR axis; stitch-sc/hist-sc 0.999 [0.925, 1.076], stitch-sc/stitch 1.063 [0.999, 1.136] (baseline stitch/hist reproduces §27 exactly, 0.973). NASA topup: no diversity, stitch-sc = stitch-IR (36.1 vs 35.9 ×1e-3). NASA walk: theta ≈ IR prior (a 0.23–0.27 V/C, b = 0), out-of-sample mismatch −0.2 to −2.2 % vs IR (−50 % vs raw); stitch-sc 71.2 vs stitch 73.4, stitch-ir 73.4, hist 70.3, hist-sc 64.2 (4 cells, nothing testable). Development could not show a gain: no within-battery condition variation (KIT, topup) or dynamic distortion (walk).
- Pre-registration: research_notes/paper1/selfcal_prereg.md (fixed before the field run; code sha256 recorded; discloses that the rwth results of the uncorrected estimators and the verifier's post-hoc findings were seen). Gates on set P: C0 label-free mechanism (out-of-sample mismatch sc < IR in ≥ 2/3 systems); H1 stitch-sc/hist-w-sc ≤ 0.85, CI hi < 1, wins ≥ 2/3; H2 stitch-sc/stitch ≤ 0.85, CI hi < 1; T stitch-sc/time ≤ 1, CI hi < 1. POSITIVE = H1 ∧ H2, PARTIAL = one, NULL = none; T separate.
- **Outcome (kernel pinn4soh-selfcal-rwth, 2.7 min; results/rwth_selfcal): VERDICT NULL, T FAIL.** Consistency: labels and every Stage-RS estimator reproduced exactly (35/35 samples, max diff 0). C0 PASS: the self-calibration lowers the out-of-sample pair mismatch below the IR axis in 11/11 P systems (median ratio 0.83; 0.47 vs the raw axis) and in 6/6 LFP systems; fitted a 0.07–0.39 V/C (median below the IR prior in 11/11), b up to 0.17 for NMC, median k > 0 in 3/11. H1 FAIL: stitch-sc/hist-w-sc 0.810 [0.471, 1.169], 5/10 systems. H2 FAIL: stitch-sc/stitch 0.631 [0.298, 1.192], 6/10. T FAIL: stitch-sc/time 3.63 [1.30, 9.77], 2/10. Reported (exploratory, uncorrected): stitch-sc/stitch-ir 0.814 [0.690, 0.941] 6/9; hist-w-sc/hist-w 1.078; every sc window estimator / time ≥ 1.8 (hist-w-sc 4.49, stitch-sc-lin 2.11, hist-w-sc-lin 1.84 [0.97, 3.66]). LFP: stitch-sc/hist-w-sc 1.52, stitch-sc/stitch 0.98, stitch-sc/time 24.3.
- Absolute (mean over P systems, pp): stitch 28.5 → stitch-ir 19.9 → stitch-sc 17.3; hist-w 18.3 → hist-w-sc 16.2; current 55.0 → 33.3; lin maps stitch-sc-lin 6.7, hist-w-sc-lin 6.2 vs time 3.6, thr 3.6, carry 5.2, no fade 7.1. Median |error| per test: stitch 16.3, stitch-ir 11.9, stitch-sc 6.2, hist-w-sc 10.4, stitch-sc-lin 4.0, no fade 4.6, time 2.0. The correction removes the current-driven failures (ID 7: stitch errors +189/−47/+48/+106 pp → −6/+2/−1/+30) but not the non-ageing level changes (ID 1 2019-07 −89, ID 6 2019-06 −75; 11/25 tests still have an sc window estimator off by > 30 pp; without ID 1 stitch-sc 13.4, hist-w-sc 12.6 vs time 3.8).
- Reading: the label-free condition correction works as a mechanism (pair consistency up in every system, the largest stitching errors from current-dependent overpotential gone, stitching error −39 % vs raw and −19 % vs IR by point estimate) but is not enough: on 10 systems the gains are not significant, the corrected memory does not beat the corrected history average, and no window estimator approaches a fleet time trend, because the dominant field errors are level shifts that do not depend on current or temperature (BMS / measurement changes such as ID 1). Not a paper-1 headline; at most a supplementary, explicitly post-hoc-motivated negative result. No post-hoc variant tried. eVTOL untouched.

## 32. Provenance of the paper-1 protocols (checked 2026-11-10, read-only)
- File mtimes looked later than results only because result files carry UTC (from kernel zips) and local files +07. Verified order protocol → Kaggle code upload → run via code-dataset versions (natsukiseba/pinn4soh-code v60, v61, v65, downloadable by number), kernel lastRunTime and session timestamps.
- kit_stitch_prereg.md sha256 e7d39d50…3dc273: written 03:54Z, in v60 (≈04:02Z), run 04:32Z; no edit since. Gates in code/log match.
- rwth_stitch_prereg.md sha256 cad6a26e…782a5f: written 05:11Z + pre-data edits until 05:20Z (gate R added, full-charge check 24 h, reference at test 0 — disclosed in its §0), in v61 (≈05:23Z), extract 05:25Z, run 06:35Z; no edit since.
- selfcal_prereg.md sha256 067f9115…87dd60: written 09:15Z, in v65 (≈09:16Z), run 09:20Z; code hashes listed in it match. Not externally registered; KIT labels and uncorrected RWTH results seen earlier → pre-specified, not blind.

## 31. P0 with original per-dataset hyperparameters and fixed seeds (pre-registered 2026-11-10 before any run)
- Question (reviewer, Limitations (ii)): does the leak result (P0 whole-life per-battery normalization vs leak-free P1/P2) hold with the per-dataset hyperparameters of Wang et al. 2024 and fixed seeds? Full pre-registration: research_notes/paper1/p0_orighp_prereg.md.
- Setup: original PINN (run_benchmark.py --models mlp), 11 groups x P0/P1/P2 x 10 seeds (0-9) = 330 runs, new flag `--orig_hp` (default off; table ORIG_HP in run_benchmark.py). Hyperparameters = argparse defaults of main_XJTU/TJU/HUST/MIT.py (batch size, early stop, lr_F, alpha, beta): XJTU 256/20/1e-3/0.7/0.2 (= our shared config), TJU 512/20/1e-3/1/0.05, HUST 512/20/5e-4/0.5/0.2, MIT 512/10/1e-3/1/0.02. Kaggle CPU kernels pinn4soh-p0orig-{xjtua,xjtub,tju,hust,mit}, 0 failed; outputs rawdata/kaggle_out/pinn4soh-p0orig-*; analysis `results analysis/p0_orighp.py` -> results/p0_orighp/{runs,table,checks}.csv, protocol_orighp.tex (table-ready rows), summary.md. The cycle-index probe does not depend on PINN hyperparameters (results/benchmark/leakage_probe.csv reused).
- Pre-specified rule: HOLDS if H1 (sign of log(P1/P0) agrees with the published ratio in >= 9 of 11 groups) and H2 (t-only probe P0 <= new PINN P0 in >= 5 of 11). Secondary S1-S7 (P2/P0 signs, large-effect groups, ranges, Spearman, Holm-MWU counts, MIT sensitivity, new-vs-published P0) reported only.
- **Outcome: HOLDS (H1 9/11, H2 6/11).** Mean RMSE x 1e3 P0/P1/P2 (P1/P0, P2/P0): XJTU-2C 9.62/9.42/10.52 (0.98, 1.09); 3C 13.12/14.02/11.11 (1.07, 0.85); R2.5 10.93/11.18/11.68 (1.02, 1.07); R3 11.50/10.64/14.07 (0.93, 1.22); RW 13.22/16.30/13.96 (1.23, 1.06); satellite 11.19/11.38/11.91 (1.02, 1.06); TJU-0 17.23/15.56/9.39 (0.90, 0.54); TJU-1 11.70/7.32/6.08 (0.63, 0.52); TJU-2 9.25/10.23/12.62 (1.11, 1.36); HUST 9.88/20.50/19.39 (2.07, 1.96); MIT 9.87/9.82/3.78 (0.99, 0.38).
  - H1 passes exactly at threshold: the two sign flips vs the published run are ties (XJTU-2C 0.980 vs 1.022; MIT 0.995 vs 1.0003). S5 excluding MIT: 9/10. S1 (P2/P0 sign): 10/11 (only XJTU-RW, 1.056 vs 0.986, a tie). S2: all 5 large-effect groups (HUST, MIT, TJU-0, TJU-1, TJU-2) keep sign and size within a factor 1.5 of the published ratio. S3: P2/P0 range 0.38-1.96 (paper 0.38-2.02), P1/P0 0.63-2.07; Spearman of log ratios new vs published 0.98 (P2/P0), 0.96 (P1/P0). S4: P2 vs P0 significant (Holm 0.05) in 7 of 11 (XJTU-3C, TJU-0, TJU-1, MIT improve; XJTU-R3, TJU-2, HUST degrade; published: 7, satellite instead of 3C), P1 vs P0 in 4 (published 5). S6: new P0 higher than the published P0 in 9 of 11 groups (+0.4 to +12.5 %, TJU-0 +12.5 %, TJU-2 +11.7 %). Probe t-only P0 <= PINN in the same 6 groups (XJTU-2C, R2.5, R3, RW, satellite, TJU-2); HUST (10.43 vs 9.88, +5.6 %) and XJTU-3C (+0.6 %) near matches; probe degrades under P2 in 10 of 11.
  - Use in the paper: Limitation (ii) can state that repeating the PINN runs with the per-dataset hyperparameters of the original scripts and 10 fixed seeds leaves the conclusions unchanged (directions of all effects larger than 5 % kept, P2/P0 range 0.38-1.96, probe matches in the same 6 groups); the paper's tables still use the shared configuration.
