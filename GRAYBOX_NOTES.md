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
