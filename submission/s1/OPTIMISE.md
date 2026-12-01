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

## Lượt 1 (tag: workers, commit: e19f008 · kết quả: fcb9b49)

- Nút thắt mình thấy: Data loading / CPU chuẩn bị batch với NUM_WORKERS=0, khiến việc chuẩn bị batch diễn ra tuần tự và làm GPU phải chờ dữ liệu.
- Mình đổi gì: Tăng NUM_WORKERS của DataLoader từ 0 → 3 để chuẩn bị batch kế tiếp song song với quá trình xử lý batch hiện tại.
- Số trước → sau (train img/s, infer img/s, p95, agreement): train 667.0 → 935.6 img/s (1.40×, epoch 14.99 → 10.69 s); infer 1701.6 → 2034.4 img/s (1.20×); infer p95 4.33 → 5.93 ms (p50 4.09 → 4.50); cold 0.184 → 0.250 s; agreement 1.000 → 1.000; `NUM_WORKERS` 0 → 3, `pipeline_sha` 837e39bd…
- Vì sao (cơ chế): Train: Worker chuẩn bị batch kế tiếp trong nền, giảm thời gian main process phải chờ DataLoader. So với baseline 859 img/s đáng tin cậy hơn, train tăng lên 935.6 img/s, tức khoảng 1.09×; mốc 667 img/s trước đó cho mức 1.40× nhưng baseline có dao động. Throughput đo cả vòng lặp, gồm thời gian lấy batch và .to(device), nên worker có thể chuẩn bị batch trước và giảm thời gian chờ giữa các lần infer_step, giúp throughput tăng 1.20×. P95 chỉ đo infer_step giữa hai lần sync, nên không phải do loader nằm trong khoảng đo. Khi infer_step chạy, 3 worker vẫn dùng CPU để chuẩn bị batch tiếp theo; với chỉ 4 vCPU, main process có thể cạnh tranh CPU time với worker, gây jitter và làm p95 tăng. Tuy nhiên chưa có đủ lần chạy cùng code để kết luận mức tăng 4.33 → 5.93 ms vượt dao động tự nhiên. Cold tăng 0.184 → 0.250 s vì benchmark đo iter(loader) và batch đầu tiên, cũng chính là lúc các worker được khởi động.

## Lượt 2 (tag: ___, commit: ___)

- Nút thắt mình thấy: Sau khi tăng workers, data wait đã giảm mạnh từ 6.2 → 1.5 ms/step, chỉ còn khoảng 7% step, nên data loading không còn là nút thắt chính. Nút thắt hiện tại là GPU chưa được cấp việc liên tục: ProfilerStep CUDA chỉ khoảng 8.4 ms trên tổng step khoảng 20.2 ms, tức GPU chỉ bận khoảng 42% thời gian.
- Mình đổi gì: Gỡ điểm đồng bộ CPU–GPU trong vòng lặp train để kiểm tra giả thuyết CPU đang phải chờ GPU trước khi tiếp tục xếp công việc cho step tiếp theo. Chỉ thay đổi cơ chế đồng bộ, không đồng thời đổi batch size, precision hay số workers.
- Số trước → sau: Đây là giả thuyết nên chưa thể coi toàn bộ ~11.8 ms ngoài CUDA là thời gian đồng bộ. Mình kỳ vọng nếu điểm đồng bộ chiếm khoảng 2–4 ms/step, tổng step sẽ giảm từ khoảng 20.2 → 16.2–18.2 ms, tương đương train throughput khoảng 935.6 → 1,030–1,150 img/s. Nếu kết quả chỉ tăng rất ít, ví dụ <5%, thì giả thuyết CPU bị block bởi đồng bộ sẽ yếu đi và cần chuyển hướng sang CPU-bound kernel launch.
- Vì sao: Profile chứng minh GPU chỉ bận khoảng 8.4 / 20.2 ≈ 42%, nhưng chưa chứng minh phần thời gian còn lại là .item() hay một lệnh đồng bộ cụ thể. CPU ProfilerStep khoảng 20.7 ms trong khi CUDA khoảng 8.4 ms cho thấy CPU có nhiều thời gian hoạt động hơn GPU, nhưng con số này có thể bao gồm cả CPU đang launch/điều phối hàng trăm kernel ngắn, không chỉ thời gian chờ GPU. Vì vậy Lượt 2 dùng việc gỡ điểm đồng bộ như một thí nghiệm kiểm chứng: nếu throughput tăng rõ và khoảng thời gian GPU idle giảm, giả thuyết đồng bộ được ủng hộ; nếu throughput gần như không đổi, nguyên nhân có khả năng nằm ở CPU-bound kernel launch thay vì CPU chờ GPU.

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
