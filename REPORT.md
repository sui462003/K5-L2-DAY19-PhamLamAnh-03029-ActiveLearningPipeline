# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (giữ cố định cho toàn bộ `baseline`, `round0`, `round1`, `round2`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): `30` ảnh trong bộ test (chốt trước khi train với `labels/test.sha256` = `37c41c7653bd77992014678d98e07affc7845f2acb643527c3f27b813ae06e63`), gồm `96` box `car`, `11` box `truck` và `9` box `pedestrian` (tổng `116` box).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Dùng lệnh `python3 tools/al.py init --seed 42` để chọn ngẫu nhiên có tái lập `20` ảnh trải đều qua cả `7` đoạn ghi của tập pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn `3` ảnh; `R10` gồm `2` ảnh) và đảm bảo các khung hình trong cùng một đoạn cách nhau tối thiểu `3` giây. Cách chọn phân tầng theo đoạn ghi giúp vòng khởi đầu (`round0`: `car` 38, `truck` 4, `pedestrian` 4) không bị lệch vào một cảnh tĩnh duy nhất, đồng thời giảm trùng lặp khung hình liên tiếp.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có):
  - **Xe cắm trại / RV / motorhome** (ví dụ `d19_272.jpg` ở bộ test, `d19_172.jpg` ở `round1`): bỏ qua cùng nhóm với xe buýt đưa đón (không gán `car` hay `truck`) để giữ nhất quán tiêu chí xe tải chở hàng theo `docs/GUIDELINE.md`.
  - **Xe bán tải nắp thùng cao (camper shell) vs xe thùng kín (box truck)**: gán `truck` khi thùng sau đóng kín dạng hộp cao hơn mui/thân chở hàng chuyên dụng (ví dụ `d19_191.jpg`, `d19_193.jpg`, `d19_229.jpg`, `d19_245.jpg`, `d19_256.jpg`, `d19_276.jpg`); bán tải thùng hở tiêu chuẩn giữ là `car` (ví dụ `d19_188.jpg`, `d19_229.jpg`).
  - **Rơ-moóc (trailer) và đối tượng sát ngưỡng 16 px**: loại bỏ hoàn toàn rơ-moóc khung lưới (ví dụ `d19_191.jpg`, `d19_219.jpg`, `d19_276.jpg`) và kiểm tra chiều cao tối thiểu `>= 16 px` trên ảnh `480x300` trước khi giữ box (ví dụ loại xe nền quá nhỏ ở `d19_245.jpg`).
  - **Vật bị cột/cây cắt đôi**: vẽ một box bao cả hai phần nhìn thấy cùng thuộc một xe (ví dụ xe đỏ bên trái ở `d19_012.jpg`, xe trắng ở `d19_188.jpg` và `d19_207.jpg`).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.527 | 0.735 | 0.621 | 0.673 | 0.692 | 0.259 | 0.630 |
| round0 | 20 | 0.535 | 0.851 | 0.543 | 0.663 | 0.781 | 0.398 | 0.427 |
| round1 | 35 | 0.625 | 0.808 | 0.690 | 0.744 | 0.817 | 0.445 | 0.611 |
| round2 | 50 | 0.634 | 0.838 | 0.716 | 0.772 | 0.830 | 0.496 | 0.576 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 35 / 32 / 2 / 19 / 1 | `d19_091.jpg` (`uncertainty = 0.9488`), `d19_143.jpg` (`0.9252`), `d19_172.jpg` (`0.9020`): ảnh ở `round0` mới có 20 mẫu nên model tự tin thấp với hàng xe đỗ lề đường bị cây/bóng râm che khuất (`d19_091.jpg`, `d19_143.jpg`) và nhầm lẫn giữa xe cắm trại/bán tải thùng cao với `truck`/`car` (`d19_172.jpg`). Nhiều box còn lỏng biên (`32` box cần chỉnh) hoặc bị sót (`19` box thêm). |
| round2 | 15 / 15 | 38 / 8 / 1 / 7 / 3 | `d19_191.jpg` (`uncertainty = 0.9156`), `d19_230.jpg` (`0.8664`), `d19_188.jpg` (`0.8599`): ở `round2`, model bám biên tốt hơn nhiều (`38` box giữ nguyên, chỉ `8` box chỉnh), nhưng vẫn phân vân trước vật thể gần ranh giới phân loại như rơ-moóc lưới đi giữa làn (`d19_191.jpg`), xe SUV/bán tải tối màu dưới tán cây (`d19_230.jpg`) và xe tải/xe bán tải bị cắt bởi cây hoặc mép ảnh (`d19_188.jpg`, `d19_256.jpg`). |

## 4. Phân tích

- **So sánh model sau train với baseline COCO**: Sau `round2` (`50` ảnh train), **mAP50 tăng từ `0.527` (`baseline`) lên `0.634`** (+`0.107`), **F1 tăng từ `0.673` lên `0.772`** (+`0.099`), đồng thời **Precision tăng từ `0.735` lên `0.838`** và **Recall tăng từ `0.621` lên `0.716`**. Riêng ở `round0` (chỉ 20 ảnh train có 4 box `pedestrian`), AP50 `pedestrian` giảm tạm thời từ `0.630` xuống `0.427` vì dữ liệu ít và đông cứng backbone (`freeze=23`), nhưng sang `round1` (`+15` ảnh model chọn) đã hồi phục lên `0.611` và tổng thể `round2` vượt trội rõ rệt so với COCO baseline nhờ khớp đúng định nghĩa 3 lớp và ngưỡng kích thước `>= 16 px` của bài Lab.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất**: `truck` tăng từ **`0.259` (`baseline`) lên `0.496` (`round2`)** (+`0.237` AP50) và `car` tăng đều từ **`0.692` lên `0.830`** (+`0.138`). Lớp `truck` tăng mạnh nhờ quá trình active learning bổ sung trực tiếp các ca phân vân giữa `car` và `truck` (xe tải hộp, cargo van, bán tải thùng kín ở `round1` và `round2`). Tuy nhiên `0.496` vẫn thấp hơn nhiều so với `car` do bộ train chỉ có tổng `16` box `truck` (`round0`: 4, `round1`: 6, `round2`: 6) so với `158` box `car`.
  - **Kém nhất**: `pedestrian` giảm nhẹ từ **`0.630` (`baseline`) xuống `0.576` (`round2`)** (từ `0.611` ở `round1`). Nguyên nhân trực tiếp là mẫu `pedestrian` rất thưa trong tập train (`4 + 6 + 4 = 14` box trên 50 ảnh) và tập test cũng chỉ có `9` box `gt` (`tp = 5, fp = 1, fn = 4` ở `round2`), nên chỉ cần thay đổi `1`–`2` ca phát hiện hay giữ/mất nhãn (chẳng hạn người đi bộ mảnh hoặc người đi xe đạp) là `AP50` biến động đáng kể.
- **Lỗi theo ID ảnh** (dựa trên `results/round2/test_predictions.csv`, `labels/test.xml` và `results/round2/preview.jpg` ở ngưỡng `conf >= 0.25`):
  - **Ví dụ bỏ sót (`FN`) — `d19_042.jpg` và `d19_068.jpg`**: Ở `d19_042.jpg`, bộ test có `8` ground truth nhưng model chỉ phát hiện đúng `2` (`car` `[22.4, 150.9, 74.5, 177.1]` và `truck` `[294.2, 141.2, 322.5, 162.7]`), bỏ sót `4` xe hơi nhỏ ở trung cảnh (`[117, 152, 145, 170]`, `[141, 154, 164, 170]`, `[181, 147, 207, 170]`, `[203, 148, 224, 167]`), `1` `truck` nhỏ phía xa (`[268, 149, 286, 166]`) và `1` `pedestrian` mảnh (`[365, 133, 376, 168]`). Tương tự ở `d19_068.jpg`, `2` xe đỗ dưới tán cây tối bên phải (`[386, 150, 413, 167]` và `[428, 146, 454, 167]`) cũng bị bỏ sót. *Giả thuyết*: các xe ở khoảng cách xa có kích thước rất sát ngưỡng `16–20 px` trên ảnh gốc `480x300`, lại nằm chen giữa bóng cây đổ nên tương phản thấp và độ tin cậy rơi dưới ngưỡng `0.25`.
  - **Ví dụ nhận nhầm (`FP`) — `d19_024.jpg` và `d19_253.jpg`**: Ở `d19_024.jpg`, model dự đoán box `[39.2, 144.9, 84.3, 173.5]` là `car` (`conf = 0.4954`), trong khi ground truth là `truck` (`[41, 144, 86, 174]`) — một xe cargo van/xe chở hàng trắng đầu giống minivan; ngoài ra dự đoán `[113.2, 147.0, 145.6, 170.5]` (`car`, `0.4552`) khớp chồng một phần sang xe phía sau với `IoU < 0.50`. Ở `d19_253.jpg`, model cũng dự đoán nhầm một người đi xe đạp ở mép phải (`[439.2, 127.7, 466.7, 187.5]`) là `pedestrian` (`conf = 0.4698`), dù quy ước bài Lab loại trừ người đi xe đạp. *Giả thuyết*: mô hình COCO gốc vốn gán nhãn cả người đi xe đạp/cargo van tương tự `pedestrian`/`car`, nên với chỉ 50 ảnh fine-tune `freeze=23` và ít ví dụ đối chứng (negatives), đầu dò chưa triệt tiêu hết các ca biên này.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - `20` ảnh `round0` chọn ngẫu nhiên có phân tầng mang lại nền tảng đa dạng đoạn ghi nhưng trung bình chỉ `2.3` box/ảnh (`46` box) và chứa nhiều cảnh trống hoặc xe đơn giản chạy thẳng.
  - Ngược lại, các ảnh active learning chọn theo bất định ở `round1` và `round2` (trung bình `~4.7` box/ảnh ở `round1` với `88` box, `3.6` box/ảnh ở `round2` với `54` box) tập trung thẳng vào các điểm yếu của model: nhiều xe đỗ san sát bị bóng râm/cây cối che khuất (`d19_091.jpg`, `d19_012.jpg`), giao lộ đông đúc hoặc rơ-moóc/RV dễ gây nhầm lớp (`d19_172.jpg`, `d19_191.jpg`, `d19_256.jpg`), và ảnh có người đi bộ xuất hiện ở lề đường (`d19_015.jpg`, `d19_230.jpg`, `d19_263.jpg`). Chính sự tập trung vào mẫu khó này giúp mAP50 nhảy từ `0.535` lên `0.625` chỉ sau 15 ảnh `round1` (và tiếp tục lên `0.634` ở `round2`).

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Thứ nhất, cả `30` ảnh test chỉ đến từ `3` đoạn video (`R04`, `R05`, `R06` — mỗi đoạn `10` ảnh) trong một bối cảnh giao thông đô thị ban ngày tương đối giống nhau; vì vậy điểm số chưa phản ánh khả năng tổng quát hóa sang trời tối, mưa hay đường cao tốc.
  - Thứ hai, số mẫu ground truth cho `truck` (`11` box) và `pedestrian` (`9` box) quá nhỏ so với `car` (`96` box). Sai số của chỉ `1` hoặc `2` box trên bộ test đã làm `AP50` của lớp hiếm biến động `0.04`–`0.10`, dẫn tới việc dùng `mAP50` (trung bình đều cả 3 lớp) nhạy cảm mạnh với vài mẫu `truck`/`pedestrian`.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - **Dừng ở vòng**: Dừng sau **`round2`** (`50` ảnh train = `20` ở `round0` + `15` ở `round1` + `15` ở `round2`, giữ nguyên `selections/round3.txt` và `prelabels/round3.xml` do lệnh unpack tạo sẵn) vì đà tăng tổng thể đã có dấu hiệu chững nhẹ (`mAP50` tăng mạnh `+0.090` ở `round1`, rồi tăng thêm `+0.009` từ `0.625` lên `0.634` ở `round2`) trong khi quy trình 2 vòng active learning đã chứng minh rõ tác dụng của pre-label (`kept` tăng từ `35/89` box ở `round1` lên `38/57` box ở `round2`, số box cần chỉnh giảm từ `32` xuống `8`).
  - **Nếu có thêm hai giờ**: (1) Hoàn tất gán nhãn và train tiếp **`round3`** (đặc biệt tập trung bổ sung các ảnh chứa `truck` và `pedestrian` hoặc negative samples như người đi xe đạp, rơ-moóc để đẩy `AP50 pedestrian` lên vượt `baseline`); (2) Thử nghiệm giảm `freeze` hoặc so sánh nhất quán với `yolo26s.pt` từ vòng 0 xem lớp nhỏ sát `16–20 px` như ở `d19_042.jpg` có cải thiện recall hay không.
