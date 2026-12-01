# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Lê Hoàng Sơn
- MSSV: 2A202603662
- Lớp: L3 · Track 2
- Email: leson121105@gmail.com
- Link repo bài nộp: https://github.com/Son0709/K5-L3L4-Track2-DAY17-LeHoangSon-2A202603662-GPU-Platform
- Ngày học Day17 theo lịch lớp: 01/12/2026
- Môi trường S1 và laptop S2: S1 chạy trên Kaggle (Tesla T4, driver 580.178.04, CUDA runtime 13.0, PyTorch 2.11.0+cu130, Python 3.13.16); S2 chạy trên laptop Windows 11, Python 3.12.10, 12 logic CPU.
- Nguồn S1: số đo trên GPU thật (Kaggle T4), không dùng fixture dự phòng. `results/s1.json` được export từ `bench_batch32.json` (lần đo thứ hai).

## 2. Tóm tắt cách làm

Tôi triển khai bài theo đường đi từ profile và benchmark GPU ở S1, đến chạy song song và autoscale ở S2, rồi tổng hợp thành thiết kế scale ở S3. Ở S1, tôi đo baseline trên GPU T4 thật, sau đó lần lượt thử tăng số worker, loại bỏ đồng bộ CPU–GPU không cần thiết, thử AMP và tăng batch size; mỗi lượt được lưu thành một benchmark riêng, và tag tốt nhất được export vào `results/s1.json`. S2 dùng `T_cold` từ `s1.json` để chạy lại autoscale, cùng với matrix, scaling, shard và hai chính sách CPU/queue. S3 dùng các bằng chứng đó để thiết kế scale cho ứng dụng LogiX-VN, gồm sizing, kiến trúc, scale signal và ba manifest.

Các checkpoint đã hoàn thành: S1 có benchmark GPU thật và `s1.json`; S2 có matrix 12/12 ô, scaling, shard và hai mô phỏng autoscale; S3 có `design.yaml`, `DESIGN.md` và ba manifest.

Bằng chứng có giới hạn. `s1.infer speed-up` mới đạt khoảng 1.27×, chưa đạt ngưỡng 3× của rubric (ngưỡng này chưa được hiệu chuẩn). Con số `X_gpu_img_s = 2036.27 img/s` là throughput **suy luận** đo với `INFER_BATCH = 16` trong lần chạy của tag `batch32`; nó không phải throughput batch-32 của inference, cũng không nên diễn giải thành năng lực batch-1 hoặc năng lực production online. Giá GPU trong phần cost cần có nguồn và ngày tra cứu rõ ràng. Vì vậy tôi phân biệt số đo trực tiếp, số tính từ benchmark và giả định thiết kế.

## 3. Kết quả và bằng chứng

### S1 — GPU

Dẫn đến [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md) và [s1.json](../../results/s1.json).

| Tag | Code commit | Kết quả | Raw benchmark | Train img/s | Infer img/s |
|---|---|---|---|---:|---:|
| baseline | `b7093b2` | `b7093b2` | [bench_baseline.json](../../results/s1/bench_baseline.json) | 667.0 | 1701.6 |
| workers | `e19f008` | `fcb9b49` | [bench_workers.json](../../results/s1/bench_workers.json) | 935.6 | 2034.4 |
| nosync | `3b43808` | `1a5232e` | [bench_nosync.json](../../results/s1/bench_nosync.json) | 1059.8 | 2158.7 |
| amp (không giúp ích, đã revert ở `61e8871`) | `7ac0564` | `5fb0df6`, `3d2b346` | [bench_amp.json](../../results/s1/bench_amp.json) | 980.1 | 2087.3 |
| batch32 (tag được export) | `8be410c` | `8770116` | [bench_batch32.json](../../results/s1/bench_batch32.json) | 1678.4 | 2036.3 |

- Profile summary: [baseline](../../results/s1/profile_baseline_summary.json), [workers](../../results/s1/profile_workers_summary.json).
- Môi trường: [env.json](../../results/env.json). Export: commit `501908d`.
- Trong `s1.json`: `X_gpu_img_s` = 2036.27, `T_cold_s` = 0.296 s, p95 = 5.82 ms.

Không phải mọi thay đổi đều được đo lặp lại: `amp` và `batch32` có hai lần chạy để kiểm tra độ ổn định, còn `workers` và `nosync` là các lần chạy đơn trong chuỗi tối ưu.

**AMP không giúp ích.** AMP chỉ thay đổi `train_one_epoch`, không thay đổi code inference, nên tôi không dùng chênh lệch inference giữa các lần chạy để kết luận AMP làm inference nhanh hay chậm. Ở training, so với `nosync`: (980.1 − 1059.8) / 1059.8 ≈ −7.5%. Hai lần chạy AMP cho 974.2 và 980.1 img/s, gần nhau, nên mức giảm này lặp lại được. Vì vậy AMP được revert ở commit `61e8871`.

**Batch 32.** Training đạt 1678.4 img/s, cao hơn `nosync`: (1678.4 − 1059.8) / 1059.8 ≈ +58.4%. Hai lần chạy cho 1683.3 và 1678.4 img/s nên đây là thay đổi có bằng chứng ổn định hơn AMP.

### S2 — Cụm worker

Dẫn đến [dự đoán ban đầu](../../submission/s2/predictions.yaml), [FINDINGS.md](../../submission/s2/FINDINGS.md) và [s2.json](../../results/s2.json).

- Commit lưu dự đoán trước matrix: `cd7f4d7`. `n_workers` = 8.
- Matrix, scaling, shard, autoscale: commit `666c547`. Chạy lại autoscale với `T_cold` đo được: `370e94f`.
- Bằng chứng: [matrix.json](../../results/s2/matrix.json) (12/12 ô), [scale_w1_processes.json](../../results/s2/scale_w1_processes.json), [shard.json](../../results/s2/shard.json) (0 trùng, 0 mất, imbalance 1.02), [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json).
- Code đã sửa: [demo_spawn.py](../../lab/s2/demo_spawn.py), [executors.py](../../lab/s2/executors.py), [shard.py](../../lab/s2/shard.py), `policy_queue` trong [policy.py](../../lab/s2/policy.py).
- Amdahl (W1, processes): S(1)=1.00, S(2)=1.84, S(4)=2.91, S(8)=3.18, fit cho `s ≈ 0.195` (phần không song song được; speed-up tối đa 1/s ≈ 5.1×).
- So sánh hai policy (seed 1325, `T_cold` = 0.3 s): policy CPU có p95 wait 222.0 s và `scale_changes = 0`; policy queue có p95 wait 1.0 s. Đây là cơ sở để S3 chọn queue/backlog làm scale signal thay vì CPU utilization.

### S3 — Thiết kế scale

Dẫn đến [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md) và các manifest: [inference-gpu.yaml](../../submission/s3/manifests/inference-gpu.yaml), [preprocess-cpu.yaml](../../submission/s3/manifests/preprocess-cpu.yaml), [scaling.yaml](../../submission/s3/manifests/scaling.yaml).

- Ứng dụng: LogiX-VN Package Sorting (phân loại ảnh kiện hàng). Commit thiết kế: `b3ddb28`.
- Tám câu hỏi được trả lời ở các mục 1–8 của DESIGN.md.
- Bonus: chưa làm.

## 4. Quyết định kỹ thuật

Quyết định thứ nhất là **không dùng AMP trong cấu hình cuối**. AMP làm training throughput giảm từ 1059.8 xuống 980.1 img/s (khoảng 7.5%). Inference không được dùng để đánh giá AMP vì AMP chỉ thay đổi `train_one_epoch`. Lợi ích lý thuyết của AMP không chuyển thành lợi ích đo được trên workload này.

Quyết định thứ hai là **ưu tiên giảm đồng bộ CPU–GPU và tăng batch size**. Việc bỏ `loss.item()` đưa training từ 935.6 lên 1059.8 img/s; batch 32 đưa lên 1678.4 img/s. Điều này cho thấy overhead cố định mỗi step có ảnh hưởng đáng kể.

Quyết định thứ ba là **dùng queue/backlog làm tín hiệu autoscale**. S2 cho thấy policy CPU có p95 wait 222.0 s trong khi policy queue là 1.0 s.

**Con số tôi bảo vệ khi vấn đáp: 278 replica CPU preprocessing ở peak.**

replicas = ceil(λ_peak / (X_CPU × ρ)) = ceil(10,000 / (60 × 0.60)) = ceil(277.78) = 278

Trong đó λ_peak = 10,000 request/s (2,000 trạm tương đương × 2 kiện/s × 2.5), X_CPU = 60 request/s mỗi replica (giả định bảo thủ, chưa benchmark bằng ảnh camera thật) và ρ = 0.60. Đây là kết quả sizing từ giả định, không phải số đã đo ở production. Độ nhạy: nếu X_CPU chỉ đạt 30 rps thì cần ceil(10,000 / (30 × 0.6)) = 556 replica; nếu đạt 120 rps thì cần 139.

## 5. Khó khăn và cách xử lý

**1. `git pull` trên Kaggle bị chặn bởi file kết quả cục bộ.** Lỗi xảy ra hai lần, ở lượt `workers` và `nosync`: các file kết quả benchmark đã có sẵn trên Kaggle làm `git pull` bị hủy, nên benchmark chạy trên code cũ trong khi tôi tưởng là code mới. Tôi xử lý bằng cách xóa bản kết quả cục bộ đang gây xung đột, chạy lại `git pull`, kiểm tra `pipeline_sha` trong JSON khác với lượt trước, rồi mới đo lại. Các lần đo nhầm bị loại khỏi `results/`.

**2. Lỗi mã hóa `cp1258` trên Windows.** Lỗi xảy ra khi `run.py` in các ký tự `✓` và `█` ra console Windows (không phải lỗi đọc/ghi file). Tôi đặt `PYTHONUTF8=1` để Python chạy console ở UTF-8.

**3. Hai lỗi trong `shard.py`.** `hash()` của string có hash randomization giữa các process, nên cùng một parcel ID có thể cho kết quả khác nhau ở process khác, gây trùng và mất kiện. Ngoài ra, chia theo kho làm tải lệch vì HCM chiếm 45% và HN 25% số kiện. Tôi chuyển sang `zlib.crc32` trên toàn bộ parcel ID. Kết quả kiểm tra: 0 trùng, 0 mất, imbalance 1.02.

**4. Phân biệt benchmark với giả định thiết kế.** `X_gpu_img_s = 2036.27 img/s` là throughput inference với `INFER_BATCH = 16` đo trong lần chạy của tag `batch32`; nó không phải throughput training batch 32 và không phải benchmark batch-1. Tôi ghi rõ nguồn và ngữ cảnh của từng số trước khi dùng cho sizing S3.

## 6. Tự đánh giá

Tôi tự đánh giá bài đã hoàn thành phần lớn các checkpoint CP1–CP5, có artifact tương ứng cho S1, S2 và S3.

Kết quả tự kiểm:

- `python run.py status`: 14/14 sản phẩm.
- `python run.py grade`: ước tính 62/67 điểm script. Mục còn thiếu: `s1.infer speed-up 1.27×`, ngưỡng 3.0× cho T4 được 3/8; ngưỡng GPU chưa được hiệu chuẩn (xem RUBRIC.md).
- `python run.py s3 check`: 19/19.

62/67 là điểm ước tính từ script, không phải điểm TA chính thức. Phần TA chấm (giải thích, thiết kế, vấn đáp) chưa có kết quả.

### Công cụ AI đã sử dụng

Tôi dùng hai công cụ: **Claude** (Claude Code, trong VS Code) và **ChatGPT**.

**Claude (Claude Code)** đã được dùng cho:

- viết và sửa code: `demo_spawn.py`, `executors.py`, `shard.py`, `policy_queue` trong `policy.py`; các thay đổi trong `lab/s1/pipeline.py` ở từng lượt (`NUM_WORKERS`, bỏ `.item()`, AMP, `BATCH_SIZE`) sau khi tôi viết chẩn đoán;
- viết ba file manifest trong `submission/s3/manifests/`;
- chạy các lệnh đo và kiểm tra của S2, `s3 check` và `grade`;
- điền các ô số liệu trong bảng của OPTIMISE, FINDINGS và `design.yaml` từ các file kết quả;
- đọc, nhận xét và chỉ ra lỗi trong các bản nháp OPTIMISE, FINDINGS, DESIGN và báo cáo;
- chép bản nháp `DESIGN.md` vào repo và sửa theo các nhận xét.

Phần tôi tự làm và kiểm chứng: viết các chẩn đoán, dự đoán (S1 và S2) trước khi đo, và phần lý giải trong OPTIMISE và FINDINGS; quyết định lượt tối ưu nào chạy; chạy benchmark trên Kaggle; đối chiếu số liệu với file trong `results/`; kiểm tra commit và `pipeline_sha`. AI không phải nguồn xác nhận kết quả benchmark: các kết luận về hiệu năng được xác nhận lại bằng artifact và lệnh chạy của bài.

## 7. Tài liệu tham khảo

1. Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. Technical Report, University of Toronto. Tài liệu gốc của CIFAR-10.
2. CIFAR-10 dataset, University of Toronto: https://www.cs.toronto.edu/~kriz/cifar.html. Gồm 60,000 ảnh màu 32×32 thuộc 10 lớp (50,000 train, 10,000 test). Cách lấy dữ liệu trong bài: tải bằng `torchvision`.
3. AWS, Amazon EC2 instance types (nhóm G4dn, `g4dn.xlarge` có 1 NVIDIA T4): https://aws.amazon.com/ec2/instance-types/g4/. 
4. AWS, EC2 On-Demand pricing: https://aws.amazon.com/ec2/pricing/on-demand/. Dùng cho giá $0.526/GPU-hour (g4dn.xlarge, us-east-1) trong phần cost. 
5. Nguồn nội bộ của bài: benchmark và artifact trong repository (`results/s1.json`, các benchmark S1, `results/s2.json`, matrix/scaling/shard/autoscale của S2, `design.yaml`, `DESIGN.md` và ba manifest của S3). Đây là nguồn chính cho các số liệu thực nghiệm và quyết định kỹ thuật.
