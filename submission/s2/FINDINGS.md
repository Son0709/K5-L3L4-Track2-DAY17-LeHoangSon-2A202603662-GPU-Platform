# S2 · FINDINGS

MSSV: 2A202603662 · n_workers đã chọn: 8 · commit dự đoán: cd7f4d7

## 1. Dự đoán so với số đo

Điền sau khi chạy `python run.py s2 matrix`. Lấy số đo từ `results/s2/matrix.json`.

| Ô | Dự đoán | Đo được | Đúng/sai | Giải thích (GIL, nhả GIL trong C, IO chờ, chi phí spawn...) |
|---|---|---|---|---|
| W1 threads | 0.9× | 1.11× (1.84 s; tuần tự 2.03 s) | Đúng | w1_route_cost là Python thuần, CPU-bound, giữ GIL và không có IO hay đoạn C nhả GIL. Vì vậy threads không thể thực sự chạy phần tính toán song song. Kết quả 1.11× chỉ là sai khác nhỏ/dao động đo quanh mức 1×. |
| W1 processes | 2.8× | 2.88× (0.71 s; tuần tự 2.03 s) | Đúng | Process có thể chạy phần Python CPU-bound trên các CPU khác nhau nên tránh được giới hạn GIL. Tuy nhiên speed-up không gần 8× vì phần tuần tự và overhead của process pool vẫn đáng kể; với 16 task và tối đa 8 worker, hiệu suất giảm khi tăng số worker. |
| W1 async | 1.0× | 1.06× (1.93 s; tuần tự 2.03 s) | Đúng | w1_route_cost là CPU-bound. _cpu_in_loop thực hiện CPU work trực tiếp trong coroutine và không có await nào để nhường event loop, nên các coroutine thực tế chạy tuần tự. Kết quả 1.06× chỉ là dao động đo. |
| W2 threads | 1.2× | 5.63× (0.27 s; tuần tự 1.50 s) | Sai | w2_checksum tính SHA-256 bằng C trên 160 MB trong RAM. hashlib nhả GIL khi xử lý các khối lớn, nên nhiều thread có thể thực sự chạy song song trên nhiều CPU. Vì vậy threads nhanh hơn rất nhiều so với dự đoán. |
| W2 processes | 1.5× | 2.90× (0.52 s; tuần tự 1.50 s) | Sai | Processes cũng tránh được GIL nên có thể chạy song song. Tuy nhiên kết quả thấp hơn threads (2.90× so với 5.63×) do có thêm chi phí spawn, import lại module và pickle/truyền dữ liệu giữa các process. |
| W2 async | 1.3× | 1.00× (1.49 s; tuần tự 1.50 s) | Sai | _cpu_in_loop chạy CPU work trực tiếp bên trong coroutine và không có await để nhường event loop. Vì vậy các coroutine thực tế chạy tuần tự trên event loop, nên async gần như không tạo speed-up. |
| W3 threads | 1.6× | 9.06× (0.82 s; tuần tự 7.42 s) | Sai | W3 là workload chủ yếu chờ mạng khoảng 60 ms/task. Threads có thể chồng lấp các khoảng thời gian chờ nên đạt throughput rất cao. |
| W3 processes | 1.8× | 6.72× (1.10 s; tuần tự 7.42 s) | Sai | kết quả thấp hơn threads (6.72× so với 9.06×) vì phải chịu thêm chi phí spawn, import lại module và pickle/truyền dữ liệu giữa các process. |
| W3 async | 1.4× | 8.57× (0.86 s; tuần tự 7.42 s) | Sai | Async phù hợp với workload chờ mạng: các coroutine có thể nhường event loop trong lúc chờ, nhờ đó nhiều request được chồng lấp. Vì vậy async đạt 8.57×, gần với threads. |

Các ô đoán sai và vì sao:
- W2 threads: sha256 chạy bằng C và nhả GIL khi băm khối lớn, không phải IO-bound.
- W2 processes: vẫn song song được nhưng chậm hơn threads vì spawn + import module + pickle/truyền dữ liệu.
- W2 async: _cpu_in_loop không có await để nhường event loop → chạy tuần tự.
- W3 threads: workload chờ mạng ~60 ms nên threads chồng lấp được thời gian chờ. 9.06× > 8 là speed-up đo được, không nên diễn giải thành 8 worker có năng lực tính toán >8 lần.
- W3 processes: chồng lấp được network wait nhưng chịu thêm spawn/import/pickle nên thấp hơn threads.
- W3 async: coroutine nhường event loop trong lúc chờ mạng → đạt 8.57×.

## 2. Amdahl (W1, processes)

Số đo từ `results/s2/scale_w1_processes.json`:

| n | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| thời gian (s) | 2.18 | 1.19 | 0.75 | 0.68 |
| S(n) | 1.00 | 1.84 | 2.91 | 3.18 |

- Fit `S(n) = 1 / (s + (1−s)/n)` được `s` ≈ 0.195 (cách fit: least squares trên 4 điểm S(n), quét s từ 0.0001 đến 0.9999)
- `s` cho biết phần không song song được là khoảng 19.5%. Với W1, phần này không phải IO mà chủ yếu gắn với phần tuần tự và chi phí khởi động process pool (spawn/import); phép đo đã tính cả chi phí khởi động này.
- Thí nghiệm chỉ có 16 task cho tối đa 8 worker, nên khi tăng n đến 8 không còn đủ lượng task để giữ worker bận liên tục. Máy có 12 logic CPU (và có thể chỉ khoảng 6 core vật lý), nên hiệu quả cũng không tăng tuyến tính theo số worker.
- Với n = 8, hiệu suất theo định nghĩa S(8)/8 chỉ khoảng 39.8%, cho thấy phần chi phí tuần tự + overhead đã chiếm tỷ trọng đáng kể.
- Với n → ∞, speed-up tối đa là 1/s ≈ 5.1×

## 3. Shard

- Lỗi 1: hash(key) % n sử dụng hash của Python str, có randomization giữa các process. Vì vậy cùng key = "HCM" có thể được ánh xạ sang shard khác nhau ở các process → dẫn tới trùng/mất kiện.
- Lỗi 2: parcel_id.split("-")[0] khiến shard key chính là kho. Với DEPOTS, HCM chiếm 9/20 = 45%, HN chiếm 5/20 = 25%. Nếu mỗi kho bị dồn vào một worker thì một worker phải xử lý 45% toàn bộ kiện, worker khác 25%, gây lệch tải.
- Kết quả từ `results/s2/shard.json`: processed_once 6000, duplicates 0, missing 0, imbalance 1.02

## 4. Policy A (cpu) và B (queue)

Số từ `results/s2/autoscale_cpu_sim.json` và `autoscale_queue_sim.json`, cùng seed 1325 và T_cold = 0.3 s (từ `results/s1.json`, số đo S1 thật):

| | p95 wait (s) | worker-seconds | late task-seconds | cost |
|---|---|---|---|---|
| cpu | 222.0 | 308 | 270453 | 54398.6 |
| queue | 1.0 | 760 | 0 | 760.0 |

- Vì sao policy cpu phản ứng như vậy: Worker xử lý workload IO-bound nên khi bận 100% chỉ sử dụng khoảng 15% CPU (CPU_PER_BUSY), trong khi mục tiêu CPU của policy là 60%. Vì vậy CPU không đạt ngưỡng để scale-up, dẫn tới scale_changes = 0 và policy giữ 1 worker. Kết quả là backlog tăng mạnh, p95 wait = 222.0 s và late task-seconds = 270,453. T_cold = 0.3 s hay một cold start dài hơn không làm thay đổi nguyên nhân này, vì policy cpu quyết định scale dựa trên mức CPU chứ không dựa trên thời gian worker khởi động; ở trace này nó không hề scale nên không phát sinh chi phí chờ worker mới.
- Ý tưởng của policy_queue: policy scale theo backlog = waiting + running, kết hợp với tốc độ đến để dự báo tải. Khi tính capacity, policy tính ready + starting một lần, nên worker đang khởi động đã được tính vào capacity dự kiến, tránh scale thêm chỉ vì worker đó chưa chuyển sang ready. Hai hằng số trong policy.py quyết định cách policy nhìn trước và mức độ ưu tiên xử lý backlog: LOOKAHEAD_CAP = 40: thời gian nhìn trước được tính là lookahead = min(cold_s, LOOKAHEAD_CAP). Với T_cold = 0.3 s, lookahead chỉ là 0.3 s, nên thành phần ngoại suy xu hướng gần như không đóng góp; với T_cold = 40 s, policy có thể nhìn trước tới 40 s. HORIZON = 1.0: thời gian mục tiêu để xả backlog, với need_backlog = backlog / (capacity × HORIZON). Giá trị 1.0 nghĩa là policy muốn xả backlog trong khoảng 1 giây, nên phản ứng khá tích cực khi có hàng đợi. Vì vậy, với T_cold = 0.3 s, policy vẫn phản ứng nhanh trước backlog và đạt p95 wait = 1.0 s, đồng thời thực hiện 6 lần thay đổi số worker.
- Đánh đổi giữa scale-down và cold start: Với T_cold = 0.3 s, quy tắc chờ max(15 s, T_cold) trước khi scale-down thực tế bị quyết định bởi 15 s, không phải 0.3 s. Nghĩa là cold start đã rất ngắn nhưng policy vẫn giữ worker ít nhất khoảng 15 s trước khi giảm, để tránh scale-down quá sớm rồi phải scale-up lại liên tục. Trong trace này, queue dùng 760 worker-seconds, cao hơn cpu 308 worker-seconds, nhưng đổi lại late task-seconds giảm từ 270,453 xuống 0, p95 wait giảm từ 222.0 s xuống 1.0 s, và cost giảm từ 54,398.6 xuống 760.0. Điều này cho thấy với seed này, policy chấp nhận giữ nhiều worker hơn để đổi lấy latency tốt hơn. Tuy nhiên, việc cold chỉ 0.3 s khiến trade-off này khác với trường hợp grader dùng 10–40 s: khi cold dài hơn, giữ capacity trước khi scale-down có giá trị hơn vì scale-up lại sẽ mất nhiều thời gian hơn. Vì vậy việc kiểm tra ở nhiều mức cold như 10, 20 và 40 s là quan trọng để đánh giá policy có thực sự phù hợp với điều kiện grader hay không.
- Kiểm tra trên seed khác: Có bằng chứng trên 6 ca công khai với seed 11–13 và cold 10 s/40 s cho thấy policy_queue có cost khoảng 0.60–0.66× so với reference của giảng viên. Đây là bằng chứng tốt hơn một kết quả đơn lẻ, vì hiệu quả vẫn xuất hiện trên nhiều seed và mức cold khác nhau. Giới hạn quan trọng là các trace công khai chỉ thay đổi theo seed và peak; hình dạng tải của các seed ẩn có thể khác. Vì vậy kết luận phù hợp là policy_queue cho thấy trade-off tốt trên các trace đã kiểm tra, nhưng chưa đủ bằng chứng để khẳng định nó luôn tối ưu trên mọi trace ẩn.
