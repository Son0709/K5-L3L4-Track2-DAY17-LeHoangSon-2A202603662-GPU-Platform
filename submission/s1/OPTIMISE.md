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

## Lượt 2 (tag: nosync, commit: 3b43808)

- Nút thắt mình thấy: Sau khi tăng workers, data wait đã giảm mạnh từ 6.2 → 1.5 ms/step, chỉ còn khoảng 7% step, nên data loading không còn là nút thắt chính. Nút thắt hiện tại là GPU chưa được cấp việc liên tục: ProfilerStep CUDA chỉ khoảng 8.4 ms trên tổng step khoảng 20.2 ms, tức GPU chỉ bận khoảng 42% thời gian.
- Mình đổi gì: Bỏ loss.item() mỗi step, giữ loss trên GPU, chuyển loss về CPU một lần ở cuối epoch và một lần mỗi 100 step cho dòng in. Chỉ thay đổi train_one_epoch, không đổi batch size, precision hay số workers.
- Số trước → sau: Train 935.6 → 1060 img/s (1.13×), epoch 10.69 → 9.44 s. Kết quả 1060 img/s nằm trong khoảng dự đoán 1,030–1,150 img/s. Mức tăng thực tế là khoảng +13%, cao hơn tiêu chí bác bỏ giả thuyết (<5%), nên giả thuyết CPU chờ GPU ở điểm đồng bộ được ủng hộ.
- Vì sao: Train: Khi còn .item()/điểm đồng bộ trong vòng lặp, CPU phải chờ GPU hoàn thành công việc hiện tại trước khi tiếp tục. Gỡ điểm này cho phép CPU tiếp tục xếp các lệnh/kernel của step tiếp theo thay vì bị block, nhờ đó GPU có thêm công việc được chuẩn bị sẵn và giảm thời gian GPU rảnh. Từ throughput 935.6 → 1060 img/s, thời gian tương đương mỗi step giảm khoảng 20.2 × 935.6 / 1060 ≈ 17.8 ms, tức giảm khoảng 2.4 ms/step. Con số này nằm trong vùng 2–4 ms/step đã dự đoán, nên kết quả phù hợp với giả thuyết ban đầu. Lượt này chỉ thay đổi train_one_epoch, nên mức tăng infer 2034 → 2159 img/s (+6%) và p95 5.93 → 5.62 ms không được quy cho nosync. Đây có thể được dùng như một ước lượng về dao động đo giữa các lần chạy; vì vậy phần cải thiện +13% của train đáng chú ý hơn mức +6% của infer. Kết quả 13% ủng hộ việc CPU từng bị chặn bởi đồng bộ, nhưng chưa chứng minh toàn bộ ~10 ms GPU idle trước đó là do .item(). Phần còn lại có thể đến từ CPU-bound kernel launch/điều phối và các overhead khác; với batch 16 và nhiều kernel ngắn, CPU vẫn có thể không kịp cấp việc cho GPU ngay cả sau khi bỏ đồng bộ.

## Lượt 3 (tag: batch32 , commit: 8be410c )

- Nút thắt mình thấy: Sau nosync, train đạt 1060 img/s, data wait chỉ còn 1.5 ms/step. Thử AMP/FP16 hai lần chỉ đạt 974.2 và 980.1 img/s, tức đều thấp hơn nosync khoảng 8%, trong khi hai lần AMP chỉ lệch khoảng 0.6%. Điều này phù hợp với giả thuyết phần thời gian còn lại không chủ yếu nằm ở compute FP32, mà bị chi phối đáng kể bởi CPU/kernel-launch/điều phối. Với batch 16 và ảnh 64×64, số kernel trên mỗi step lớn nhưng từng kernel tương đối nhỏ, nên tăng số ảnh xử lý trong mỗi step là hướng tiếp theo cần kiểm tra.
- Mình đổi gì: Tăng BATCH_SIZE train từ 16 → 32, giữ nguyên NUM_WORKERS=3, FP32 và cơ chế nosync. INFER_BATCH giữ nguyên để không thay đổi phép đo latency inference. Không dùng torch.compile, không dùng AMP và không thay đổi DataLoader.
- Số trước → sau: Trước khi đo, mình kỳ vọng throughput tăng khoảng 5–15%, từ 1060 → 1113–1219 img/s; nếu tăng dưới 5% (dưới khoảng 1113 img/s) thì coi hướng này chưa đủ hiệu quả. Kết quả thực tế: lần 1: 1683.3 img/s, epoch 5.9 s, loss_tail_mean=1.792, infer 2095 img/s, p95 5.74 ms, agreement 1.000; lần 2: 1678.4 img/s, epoch 6.0 s, loss_tail_mean=1.754, infer 2036 img/s, p95 5.82 ms, agreement 1.000. Hai lần train chỉ lệch khoảng 0.3%, nên mức tăng +58–59% so với nosync là rất nhất quán. Theo thang đo trực tiếp từ bench, thời gian mỗi step tăng từ 9.44/625 ≈ 15.1 ms lên khoảng 5.9/313 ≈ 18.9 ms/step (xấp xỉ tương tự với run 2: 6.0/313 ≈ 19.2 ms/step), nhưng mỗi step xử lý gấp đôi số ảnh, nên throughput tổng thể tăng mạnh.
- Vì sao: Kết quả thực tế vượt xa dự đoán 5–15% vì tăng batch size không làm mỗi step nhanh hơn; ngược lại, step từ khoảng 15.1 → 18.9 ms, nhưng số step/epoch giảm gần một nửa (625 → khoảng 313). Điều này cho thấy phần overhead cố định trên mỗi step có tỷ trọng đáng kể: khi gộp nhiều ảnh hơn vào một step, overhead CPU/kernel-launch/điều phối được amortize trên nhiều ảnh hơn, đồng thời GPU có nhiều công việc hơn trong mỗi lần launch. Vì vậy kết quả 1683.3/1678.4 img/s phù hợp với giả thuyết overhead theo step là đáng kể và việc tăng batch đã khai thác tốt hơn phần thời gian đó.

## Thay đổi KHÔNG giúp ích (bắt buộc có ít nhất một) (tag: amp, commit: 7ac0564)

- Mình kỳ vọng gì: AMP/FP16 có thể tận dụng Tensor Core trên Tesla T4 để giảm thời gian tính toán các phép convolution, từ đó tăng train throughput khoảng 10–25%.
- Số trước → sau: 1060 → 974.2 img/s ở run 1 và 1060 → 980.1 img/s ở run 2, tương đương giảm khoảng 7.4–8.1%. Hai lần chạy AMP chỉ chênh khoảng 0.6%, nên mức giảm này có tính lặp lại. loss_tail_mean = 1.953, vẫn dưới ngưỡng chất lượng 1.15 × 1.940 = 2.231.
- Vì sao không giúp (nút thắt thực sự nằm ở đâu): Kết quả phù hợp với việc pipeline không còn chủ yếu bị giới hạn bởi thời gian tính toán GPU. Với batch 16 và ảnh 64×64, các kernel tương đối nhỏ và nhiều; lợi ích tính toán của FP16 không đủ bù chi phí autocast, chuyển đổi kiểu dữ liệu và GradScaler/kiểm tra overflow. Vì vậy, nút thắt còn lại phù hợp hơn với CPU/kernel-launch/coordination overhead thay vì thuần GPU compute.

---

## Lượt chọn để export

- Tag tốt nhất: batch32 (đã chạy `python run.py s1 export --tag batch32`; `s1.json` lấy từ lần đo thứ hai của `bench_batch32.json`)
- Tổng kết: baseline → tốt nhất, train 667.0 → 1678.4 img/s = 2.52×, infer 1701.6 → 2036.3 img/s = 1.20×
- Cold start của lượt chọn: 0.296 s (số này dùng cho S2 và S3). Cold gồm những phần nào, và vì sao con số này nhỏ: 0.296 s (số này dùng cho S2 và S3). Cold start của bench tính từ lúc dựng model, nạp trọng số, chạy prepare_for_inference, đến khi batch inference đầu tiên chạy xong; đồng thời có cả thời gian iter(loader) để khởi động DataLoader worker. Baseline không dùng worker nên cold start chỉ 0.184 s, còn batch32 dùng NUM_WORKERS=3 nên tăng lên 0.296 s, tức tăng khoảng 0.112 s (~61%). Tuy nhiên tổng cold start vẫn chỉ khoảng 0.3 s, vì các bước dựng model/nạp trọng số/chuẩn bị inference và batch đầu tiên đều khá nhanh; phần tăng thêm chủ yếu đến từ việc khởi động worker. Con số này vẫn rất nhỏ so với SLO 200 ms nếu SLO được áp cho latency inference của từng request, nhưng cold start là một metric riêng nên cần giữ lại để đánh giá ở S2/S3.

## Câu hỏi tự kiểm
- Nếu chỉ sửa một thứ thì chọn gì, và profile nào cho biết: Sau khi tăng workers, data wait giảm từ 6.2 → 1.5 ms/step, cho thấy DataLoader không còn là nút thắt chính. Profile sau workers cho thấy ProfilerStep CUDA ≈ 8.4 ms trên khoảng 20.2 ms/step, GPU chỉ bận khoảng 42% thời gian; đồng thời Lượt 2 bỏ loss.item() giúp train tăng 935.6 → 1060 img/s (+13%). Vì vậy nếu chỉ được sửa một thứ ở giai đoạn đó, mình chọn loại bỏ điểm đồng bộ CPU–GPU trong vòng lặp train. Profile cho biết CPU vẫn dành một phần đáng kể thời gian ngoài CUDA và GPU chưa được cấp việc liên tục.
- Throughput tăng thì p95 latency thế nào, và với SLO 200 ms thì chọn batch nào: Với batch32, train throughput tăng lên 1678.4 img/s, nhưng p95 inference là khoảng 5.82 ms, so với 4.33 ms ở baseline. Như vậy p95 có tăng, nhưng vẫn thấp hơn rất nhiều so với SLO 200 ms. Vì INFER_BATCH_SIZE được giữ nguyên ở 16, thay đổi BATCH_SIZE train từ 16 → 32 không làm tăng batch latency inference một cách trực tiếp. Do đó, nếu lựa chọn giữa batch train 16 và 32 trong phạm vi benchmark này, mình chọn batch32 vì throughput train tăng mạnh trong khi p95 vẫn cách rất xa SLO 200 ms.
- Cold start gồm những phần nào: Cold start gồm thời gian dựng model → nạp trọng số → prepare_for_inference → iter(loader)/khởi động DataLoader worker → chạy xong batch inference đầu tiên. Với baseline, cold start là 0.184 s; với lượt batch32 là 0.296 s. Phần tăng khoảng 0.112 s phù hợp với chi phí khởi động thêm 3 worker, trong khi tổng thời gian vẫn chỉ khoảng 0.3 s.
