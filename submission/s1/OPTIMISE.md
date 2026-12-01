# S1 · OPTIMISE

GPU: Tesla T4 (Kaggle) · MSSV: 2A202603662
Mỗi lượt: một thay đổi, một tag, một commit. Số lấy từ `results/s1/bench_<tag>.json` và `python run.py s1 report`.

## Baseline (tag: baseline)

| Chỉ số | Giá trị |
|---|---|
| train img/s | 667.0 (10000 ảnh, 625 step, batch 16, NUM_WORKERS=0) |
| epoch (s) | 14.99 |
| infer img/s | 1701.6 (batch 16) |
| p95 latency (ms) | 4.33 (p50 4.09) |
| cold start (s) | 0.184 |
| agreement | 1.000 |
| chờ dữ liệu / step (ms) | 6.22 |
| move + compute / step (ms) | 16.31 |

**Chẩn đoán nút thắt (viết TRƯỚC khi sửa code):**
- Nút thắt là (data / transfer / compute): Data + CPU/synchronization; GPU đang bị under-utilized
- Bằng chứng trong profile: Một step khoảng 22.5 ms nhưng CUDA ProfilerStep chỉ khoảng 6.9 ms, tức GPU thực sự bận khoảng 31% thời gian. Chờ dữ liệu mất 6.22 ms (~28% step) với NUM_WORKERS=0, cho thấy CPU chuẩn bị batch đang tạo một khoảng chờ đáng kể. move + compute là 16.31 ms nhưng không thể quy toàn bộ cho GPU compute; phần này còn có thể gồm transfer, kernel launch và synchronization. Self CUDA total khoảng 479 ms trong khi Self CPU total khoảng 1.043 s trên 35 step, cho thấy CPU/GPU chưa được sử dụng đồng thời hiệu quả.
- Nếu chỉ được sửa một thứ, chọn: Tăng NUM_WORKERS của DataLoader để chuẩn bị batch song song, thay vì để NUM_WORKERS=0. Đây là một thay đổi duy nhất, trực tiếp nhắm vào 6.22 ms thời gian chờ dữ liệu và nhằm che phần thời gian CPU chuẩn bị batch bằng thời gian GPU đang xử lý batch trước. Việc kiểm tra hoặc loại bỏ synchronization sẽ để dành cho lượt thử nghiệm sau.
- Kỳ vọng sau khi sửa: Nếu có thể che hoàn toàn 6.22 ms chờ dữ liệu thì thời gian step lý tưởng giảm từ khoảng 22.5 ms xuống khoảng 16.3 ms, tương đương trần throughput khoảng 1.38×, tức khoảng 920 img/s so với baseline 667 img/s. Tuy nhiên, tăng worker không làm biến mất khoảng ~9 ms còn lại không được giải thích bởi CUDA compute, nên thực tế sẽ thấp hơn trần này. Vì vậy kỳ vọng hợp lý cho Lượt 1 là khoảng 750–850 img/s, với agreement giữ ở 1.000.

---

## Lượt 1 (tag: ___, commit: ___)

- Nút thắt mình thấy:
- Mình đổi gì:
- Số trước → sau (train img/s, infer img/s, p95, agreement):
- Vì sao (cơ chế):

## Lượt 2 (tag: ___, commit: ___)

- Nút thắt mình thấy:
- Mình đổi gì:
- Số trước → sau:
- Vì sao:

## Lượt 3 (tag: ___, commit: ___)

- Nút thắt mình thấy:
- Mình đổi gì:
- Số trước → sau:
- Vì sao:

## Thay đổi KHÔNG giúp ích (bắt buộc có ít nhất một) (tag: ___, commit: ___)

- Mình kỳ vọng gì:
- Số trước → sau:
- Vì sao không giúp (nút thắt thực sự nằm ở đâu):

---

## Lượt chọn để export

- Tag tốt nhất: ___ (đã chạy `python run.py s1 export --tag ___`)
- Tổng kết: baseline → tốt nhất, train ___×, infer ___×
- Cold start của lượt chọn: ___ s (số này dùng cho S2 và S3)

## Câu hỏi tự kiểm
- Nếu chỉ sửa một thứ duy nhất, chọn thứ gì và profile nào cho biết điều đó?
- Throughput tăng thì p95 latency tăng hay giảm? Với SLO 200 ms ở S3 thì chọn batch nào?
- Cold start gồm những phần nào?
