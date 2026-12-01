# LogiX-VN Package Sorting

> Thiết kế hệ thống nhận ảnh kiện hàng từ camera, tiền xử lý trên CPU và phân loại bằng ResNet-18 trên GPU để trả nhãn cho băng chuyền. Các số đo S1/S2 được tách khỏi các giả định sizing; các giả định chưa được benchmark được ghi rõ.

## 1. Ứng dụng và tải

### 1.1. Request path

Một request tương ứng với một ảnh của một kiện hàng:

```text
Camera tại trạm
      |
      v
JPEG decode + resize/normalize (CPU)
      |
      v
Queue
      |
      v
Dynamic batching
      |
      v
ResNet-18 inference (NVIDIA T4)
      |
      v
Label / confidence
      |
      v
Băng chuyền / nhánh xử lý
```

Điểm quan trọng của LogiX-VN khác một web service thông thường là request gắn với một kiện hàng vật lý. Nếu prediction chậm, kiện có thể phải chờ trên băng chuyền; nếu prediction sai, hậu quả là phân loại sai kiện chứ không chỉ là một HTTP request thất bại.

### 1.2. Giả định tải

Tôi lấy 20 trạm phân loại là quy mô hiện tại. Mỗi trạm xử lý trung bình 2 kiện/s. Hệ số cao điểm là 2.5x.

Thiết kế yêu cầu phục vụ 100x quy mô hiện tại, nên số trạm tương đương ở peak design là:

`20 x 100 = 2,000 trạm tương đương`.

Tải peak:

`2,000 x 2 kiện/s x 2.5 = 10,000 rps`.

Do đó các số dùng trong sizing là:

| Tham số | Giá trị |
|---|---:|
| Trạm hiện tại | 20 |
| Scale factor | 100x |
| Trạm tương đương | 2,000 |
| Tốc độ | 2 kiện/s/trạm |
| Peak-to-average | 2.5x |
| Peak load | **10,000 rps** |
| SLO | **p95 <= 200 ms** |

Đây là design assumption, không phải telemetry thực tế của LogiX-VN. Lý do chọn 2 kiện/s/trạm là một mức tải đủ cụ thể để chuyển yêu cầu "100x" thành workload có thể sizing. Hệ số 2.5x tạo headroom cho giờ cao điểm thay vì sizing đúng theo tải trung bình. SLO p95 200 ms được chọn vì đây là hệ thống real-time trên băng chuyền: 200 ms đủ rộng để chứa preprocessing, một cửa sổ batching ngắn và inference, nhưng vẫn buộc hệ thống phản hồi nhanh.

---

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào?

Không nên kết luận bottleneck chỉ từ việc GPU có hay không có nhiều utilization. S1 và S2 cho hai tín hiệu khác nhau.

### 2.1. Bằng chứng từ S1

Benchmark S1 trên Tesla T4 cho inference path đạt:

- `X_gpu = 2036.273 img/s`
- batch size = 16
- p95 inference khoảng 5.8 ms ở các run tốt nhất được dùng trong thiết kế
- `T_cold = 0.29555397599961 s`

Con số 2036 img/s là throughput đo với batch 16, không phải capacity của một request lẻ.

Đối với batch 1, tôi dùng một phép quy đổi thiết kế từ p50 khoảng 4.47 ms của một batch 16:

`1 / 0.00447 ~= 224 rps`.

Đây là **ước lượng**, chưa phải benchmark batch=1. Nó cho thấy nếu không batching thì capacity có thể thấp hơn rất nhiều so với 2036 img/s.

### 2.2. Bằng chứng gián tiếp từ training, và giới hạn của nó

Các kết quả dưới đây đến từ **pipeline huấn luyện** ở S1, không phải từ một dịch vụ suy luận online:

- `NUM_WORKERS` 0 → 3: data wait giảm từ khoảng 6.2 xuống 1.5 ms/step.
- Bỏ điểm đồng bộ `loss.item()`: throughput train tăng từ khoảng 935.6 lên 1060 img/s.
- Tăng batch train từ 16 lên 32: throughput train tăng từ 1060 lên khoảng 1678.4 img/s; mỗi step chậm hơn nhưng xử lý gấp đôi số ảnh, nên overhead cố định mỗi step được chia cho nhiều ảnh hơn.

Các thí nghiệm này cho thấy CPU-side overhead và overhead cố định mỗi step có ảnh hưởng đáng kể đến một pipeline GPU. Chúng **không đo** thời gian JPEG camera → decode → resize → normalize của dịch vụ suy luận production, nên không đủ để khẳng định tầng preprocessing của production là bottleneck. Vì vậy `60 rps/replica` ở tầng CPU được coi là một design assumption cần benchmark bằng ảnh camera thật, không phải số đo S1.

**Về khoảng cách giữa 0.39 ms và 16-17 ms mỗi ảnh.** Ở S1, 6.2 ms data wait cho 16 ảnh tương ứng khoảng 0.39 ms/ảnh. Đó là thời gian chờ quan sát trong benchmark training với ảnh CIFAR nhỏ đã nằm sẵn trong pipeline, không phải thời gian end-to-end để xử lý một ảnh camera thật. Một request production phải nhận ảnh, decode JPEG, resize, normalize, sao chép dữ liệu và làm các bước tiền xử lý khác. Vì chưa có benchmark bằng ảnh camera thật, tôi không dùng 0.39 ms/ảnh làm capacity production. Tôi chọn 16-17 ms/ảnh (tương đương `60 rps/replica`) như một **assumption bảo thủ**; S1 chỉ đóng vai trò mốc tham chiếu, không phải nguồn suy ra con số này.

### 2.3. Bằng chứng từ S2

S2 cho thấy queue-based policy phản ứng với backlog tốt hơn CPU-based policy:

| Policy | p95 wait |
|---|---:|
| CPU | 222 s |
| Queue | 1 s |

Vì vậy ở LogiX-VN, queue depth là tín hiệu scale phù hợp hơn việc chỉ nhìn CPU utilization. Đặc biệt, CPU preprocessing có thể bão hòa trong khi GPU vẫn còn capacity.

### 2.4. Kết luận bottleneck

Với các giả định hiện tại, **CPU preprocessing là tầng có rủi ro chi phí và capacity lớn nhất**, vì sizing ra 278 replica peak, trong khi GPU dynamic batching chỉ cần 8 replica.

Tuy nhiên `60 rps/replica` của CPU là assumption, không phải benchmark production. Đây là biến cần benchmark lại bằng ảnh camera thật trước khi triển khai.

---

## 3. Sizing

Tôi tách hai tầng vì CPU preprocessing và GPU inference có capacity khác nhau.

Công thức chung:

`replicas_peak = ceil(lambda * load_share / (X * target_util))`

Và Little's Law:

`L = lambda * W`

### 3.1. CPU preprocessing

Giả định:

- `lambda = 10,000 rps`
- `X = 60 rps/replica`
- `target_util = 0.60`
- `W = 0.020 s`

Capacity cần:

`ceil(10000 / (60 x 0.60)) = ceil(277.78) = 278 replicas`.

In-flight:

`L = 10000 x 0.020 = 200 requests`.

Ở tải trung bình:

`lambda_avg = 10000 / 2.5 = 4000 rps`.

Số replica tối thiểu theo capacity:

`ceil(4000 / (60 x 0.60)) = ceil(111.11) = 112 replicas`.

Vì vậy:

- `replicas_min = 112`
- `replicas_peak = 278`

### 3.2. GPU inference - batch 1

Nếu xử lý request lẻ:

- `X = 224 rps/replica` (ước lượng từ p50 4.47 ms)
- `target_util = 0.70`
- `W = 0.005 s`

Peak:

`ceil(10000 / (224 x 0.70)) = ceil(63.78) = 64 replicas`.

Little's Law:

`L = 10000 x 0.005 = 50 requests`.

Đây là phương án đơn giản về latency nhưng rất tốn GPU.

### 3.3. GPU inference - dynamic batching

Phương án chính dùng số đo S1:

- `X = 2036.2730854468396 rps/replica`
- batch = 16
- `target_util = 0.70`
- `W = 0.030 s`

Peak:

`ceil(10000 / (2036.2730854468396 x 0.70)) = ceil(7.02) = 8 replicas`.

Little's Law:

`L = 10000 x 0.030 = 300 requests`.

Ở tải trung bình 4000 rps:

`ceil(4000 / (2036.2730854468396 x 0.70)) = 3 replicas`.

Do đó tôi chốt:

| Tầng | X | rho | Peak replicas | Min replicas | W | L |
|---|---:|---:|---:|---:|---:|---:|
| CPU preprocess | 60 rps | 0.60 | **278** | **112** | 20 ms | 200 |
| GPU batch 1 | 224 rps | 0.70 | 64 | — | 5 ms | 50 |
| GPU dynamic batch | 2036.273 rps | 0.70 | **8** | **3** | 30 ms | 300 |

`W = 30 ms` của dynamic batching là giả định, không phải số đo S1. Nó cần được kiểm chứng bằng benchmark online có queue và batch window thật.

### 3.4. Cold start và replicas_min

Tôi giả định pod production có `cold_start_s = 40 s`. Đây không phải `T_cold = 0.29555397599961 s` của S1. S1 chỉ đo benchmark/model path; pod thật còn có image pull, container startup, CUDA initialization và model loading.

Nếu scale từ zero ở peak:

`lambda x T_cold = 10000 x 40 = 400,000 requests`.

Ngay cả ở tải trung bình:

`4000 x 40 = 160,000 requests`.

Trong evidence chính thức của S2 (`results/s2.json`), policy queue có p95 wait 1.0 s so với 222.0 s của policy CPU ở `T_cold = 0.3 s`. Điều này hỗ trợ lựa chọn scale theo queue. Với cold start production giả định 40 s, tôi không dùng một kết quả replay ngoài `results/s2.json` làm evidence định lượng; 40 s được dùng như một assumption để tính headroom `λ·T_cold`. Vì vậy không scale GPU từ zero.

Tôi chọn `replicas_min = 3` cho GPU:

1. 3 replica đủ capacity cho tải trung bình 4000 rps theo công thức.
2. Có ít nhất 2 replica còn lại nếu một replica lỗi.
3. Scale từ 0 không thể đáp ứng SLO 200 ms với cold start 40 s.

### 3.5. Nếu các assumption sai

Các số `60 rps/replica` (CPU) và `2036.273 rps/replica` (GPU, batch 16 offline) chưa được đo trong điều kiện production. Bảng dưới cho thấy kiến trúc thay đổi thế nào nếu chúng sai (công thức `ceil(10000 / (X x rho))`):

| Kịch bản | Giả định thay đổi | Kết quả |
|---|---|---|
| A. Preprocessing nhanh hơn | X_CPU = 120 rps | `ceil(10000 / (120 x 0.60)) = 139` replica (giảm từ 278) |
| B. Preprocessing chậm hơn | X_CPU = 30 rps | `ceil(10000 / (30 x 0.60)) = 556` replica; CPU thành bottleneck nghiêm trọng, cần tối ưu decode/resize hoặc chuyển một phần preprocessing sang GPU |
| C. Batching online không đạt 2036 rps | X_GPU = 1000 rps | `ceil(10000 / (1000 x 0.70)) = 15` replica (tăng từ 8) |
| D. Cửa sổ batch 20 ms không đủ | Cần chờ lâu hơn để gom đủ batch 16 | Latency có thể tiến gần SLO 200 ms; không nên cố giữ 2036 rps bằng mọi giá |

Với kịch bản D, chiến lược hợp lý là batch thích ứng: khi queue thấp thì dùng batch nhỏ để giữ latency thấp, khi queue cao thì dùng batch lớn để tăng throughput. Cửa sổ và kích thước batch không nên là một giá trị cứng trong mọi trạng thái tải.

---

## 4. Kiến trúc

### 4.1. Logical architecture

```text
                         +----------------------+
Camera / Sorting Station |  Ingress / Gateway   |
          10,000 rps     +----------+-----------+
                                    |
                                    v
                         +----------------------+
                         | Preprocess Queue     |
                         +----------+-----------+
                                    |
                    +---------------+---------------+
                    |                               |
                    v                               v
          +---------------------+         Queue depth metric
          | CPU preprocess      |                  |
          | 112 -> 278 replicas |<-----------------+
          | decode/resize/norm  |
          +----------+----------+
                     |
                     v
              +-------------+
              | Inference   |
              | Queue       |
              +------+------+
                     |
                     v
          +----------------------+
          | Dynamic Batch        |
          | batch window = 20 ms |
          +----------+-----------+
                     |
                     v
          +----------------------+
          | T4 Inference         |
          | 3 -> 8 replicas      |
          | 1 T4 / replica       |
          | GPU-stage W ~ 30 ms  |
          +----------+-----------+
                     |
                     v
          +----------------------+
          | Label + confidence   |
          +----------+-----------+
                     |
                     v
                 Conveyor

Scaling:
CPU queue_depth -----------------> CPU Deployment
GPU queue_depth -----------------> GPU Deployment
```

Hai tầng có autoscaling độc lập vì chúng có capacity khác nhau.

CPU scale theo queue depth vì CPU utilization không phải proxy đủ tốt cho backlog. GPU cũng scale theo queue depth vì mục tiêu thực tế là giữ queue và latency trong SLO.

### 4.2. Tại sao dynamic batching?

Batch 1 cần 64 GPU replicas theo giả định hiện tại. Dynamic batching chỉ cần 8.

Đổi lại, `W` thiết kế của tầng GPU tăng từ 5 ms lên 30 ms. Cần phân biệt hai con số:

- **20 ms** là cửa sổ chờ gom batch (`BATCH_WINDOW_MS`) được cấu hình trong manifest.
- **30 ms** là latency budget giả định cho toàn bộ tầng GPU inference trong `design.yaml` (`latency_s: 0.030`), gồm thời gian chờ gom batch và thời gian xử lý. Đây không phải cửa sổ batch.

```text
request -> queue -> batch window = 20 ms -> T4 inference -> GPU-stage W ~ 30 ms (design budget)
```

SLO:

`30 ms < 200 ms`.

Do đó dynamic batching có đủ latency budget để đổi lấy mức giảm GPU rất lớn.

---

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào?

### 5.1. GPU chính

Chọn **NVIDIA T4** vì đây là GPU đã có benchmark thực tế trong S1:

`2036.273 img/s` với batch 16.

Tôi không thay GPU trong bài sizing để tránh biến đổi benchmark thành một con số suy đoán.

### 5.2. Số GPU

Phương án chính:

- 3 GPU minimum
- 8 GPU peak
- 1 T4 cho mỗi inference replica

Ở peak:

`8 x 2036.273 x 0.70 ~= 11,404 rps`

Capacity danh nghĩa có headroom so với 10,000 rps.

### 5.3. GPU sharing

Chọn:

`sharing: dedicated`

Một inference replica giữ một T4.

Lý do:

- throughput benchmark S1 được diễn giải trực tiếp thành capacity/replica;
- latency của conveyor cần ổn định;
- tránh contention giữa các workload khác;
- sizing và failure isolation đơn giản.

Không chọn time-slicing/MPS/MIG làm phương án chính vì bài toán này ưu tiên predictable latency hơn việc nhồi nhiều workload lên cùng GPU.

---

## 6. Manifest

Ba file trong `manifests/` mô tả tầng quan trọng nhất. Image, registry, `nodeSelector` và tên Redis là giá trị minh họa; thiết kế này chưa được triển khai trên một cụm thật.

### 6.1. `inference-gpu.yaml` (tầng GPU)

| Thiết lập | Giá trị |
|---|---|
| Deployment | `logix-inference-gpu`, `replicas: 3` (= `replicas_min`) |
| Image | `registry.example.com/logix-vn/resnet18-server:1.0` (minh họa) |
| Port | 8080 (`http`) |
| Env | `BATCH_MAX=16`, `BATCH_WINDOW_MS=20`, `QUEUE_URL=redis://logix-queue:6379/0` |
| Resources | requests: cpu 2, memory 6Gi; limits: cpu 3, memory 8Gi, `nvidia.com/gpu: 1` |
| `startupProbe` | `/ready`, mỗi 2 s, `failureThreshold: 45` (tối đa 90 s; cold start giả định 40 s) |
| `readinessProbe` | `/ready`, mỗi 5 s, `failureThreshold: 2` |
| `livenessProbe` | `/healthz`, mỗi 10 s, `failureThreshold: 3` |
| Cập nhật | `RollingUpdate`, `maxUnavailable: 0`, `maxSurge: 1` |
| Lập lịch | `nodeSelector: accelerator=nvidia-t4`, toleration cho taint `nvidia.com/gpu` |
| Service | `logix-inference-gpu`, cổng 80 → `http` |
| PodDisruptionBudget | `minAvailable: 2` |

`/ready` chỉ được trả OK sau khi mô hình đã nạp và batch khởi động đã chạy xong. `/healthz` chỉ kiểm tra tiến trình còn phản hồi, tách khỏi `/ready` để pod đang quá tải không bị restart.

### 6.2. `preprocess-cpu.yaml` (tầng CPU)

| Thiết lập | Giá trị |
|---|---|
| Deployment | `logix-preprocess-cpu`, `replicas: 112` (= `replicas_min`) |
| Image | `registry.example.com/logix-vn/preprocess:1.0` (minh họa) |
| Port | 8080 (`http`) |
| Env | `QUEUE_URL=redis://logix-queue:6379/0`, `INFERENCE_URL=http://logix-inference-gpu` |
| Resources | requests: cpu 1, memory 512Mi; limits: cpu 1, memory 1Gi |
| `readinessProbe` | `/ready`, mỗi 5 s, `failureThreshold: 2` |
| `livenessProbe` | `/healthz`, mỗi 10 s, `failureThreshold: 3` |
| Cập nhật | `RollingUpdate`, `maxUnavailable: 10%`, `maxSurge: 10%` |
| Service | `logix-preprocess-cpu`, cổng 80 → `http` |

Mỗi pod dùng đúng 1 CPU. Do tiền xử lý bằng Python thuần có hệ số Amdahl `s ~ 0.195` ở S2, tầng này scale bằng nhiều pod nhỏ thay vì nhiều process trong một pod.

### 6.3. `scaling.yaml` (KEDA)

| ScaledObject | min / max replica | Trigger |
|---|---|---|
| `logix-inference-gpu` | 3 / 8 | Redis list `logix:inference` tại `logix-queue:6379`, `listLength: "40"` |
| `logix-preprocess-cpu` | 112 / 278 | Redis list `logix:preprocess` tại `logix-queue:6379`, `listLength: "2"` |

Cả hai dùng `pollingInterval: 5` và `cooldownPeriod: 120`. `listLength` được lấy từ `L = λW` chia cho số replica đỉnh: GPU `300 / 8 ~ 38` (làm tròn 40); CPU `200 / 278 ~ 0.7` (đặt 2 để hàng đợi mỗi pod ngắn). `minReplicaCount` bằng `replicas_min` để không scale từ zero. Tín hiệu scale là độ dài hàng đợi, không phải CPU.

---

## 7. Khi nó hỏng

### Failure mode 1: Ảnh camera bất thường

**Tình huống:** camera bị mờ, thiếu sáng, lệch góc hoặc kiện có hình dạng khác dữ liệu huấn luyện. Model vẫn có thể trả một label hợp lệ nhưng confidence thấp hoặc sai.

**Metric phát hiện:**
- confidence score;
- tỷ lệ prediction dưới threshold;
- tỷ lệ low-confidence theo từng camera/trạm.

**Hành động:**
- đưa kiện sang nhánh kiểm tra thủ công hoặc yêu cầu chụp lại;
- nếu một camera có low-confidence tăng đột biến thì cảnh báo và kiểm tra camera.

Đây là failure mode đặc thù của hệ thống thị giác; HTTP 200 không có nghĩa là nghiệp vụ thành công.

### Failure mode 2: Queue vượt khả năng hấp thụ trong cold start

**Tình huống:** peak tăng nhanh, queue tăng nhanh hơn tốc độ pod mới trở nên ready. Với `cold_start_s = 40 s`, scale từ zero có thể để lại backlog rất lớn.

**Metric phát hiện:**
- `queue_depth`;
- tốc độ tăng queue;
- p95 end-to-end latency;
- tỷ lệ request vượt SLO 200 ms.

**Hành động:**
- scale theo queue depth;
- giữ `replicas_min` thay vì scale từ zero;
- ưu tiên xử lý backlog và áp dụng backpressure nếu queue tiếp tục tăng.

Lý do chọn minimum GPU = 3 là để hệ thống không phải chờ 40 s mới có capacity.

### Failure mode 3: CPU preprocessing bão hòa trước GPU

**Tình huống:** JPEG decode/resize/normalize tốn CPU, khiến request xếp hàng ở preprocessing trong khi GPU vẫn chưa đạt target utilization.

**Metric phát hiện:**
- CPU utilization;
- CPU queue depth;
- GPU utilization;
- p95 end-to-end latency.

Dấu hiệu quan trọng là **CPU queue tăng nhưng GPU vẫn còn capacity**.

**Hành động:**
- scale thêm `preprocess-cpu` replicas;
- tối ưu decode/resize;
- giảm kích thước ảnh nếu chất lượng model cho phép;
- không scale GPU chỉ vì tổng request queue tăng khi queue thực tế nằm ở CPU.

Ba failure mode này tương ứng với ba loại rủi ro khác nhau: **chất lượng dữ liệu**, **capacity/cold-start**, và **bottleneck giữa các tầng**.

---

## 8. Chi phí và một phương án rẻ hơn

### 8.1. Baseline cost

Tôi dùng AWS `g4dn.xlarge` làm giá tham chiếu. Instance này có 1 NVIDIA T4 và giá On-Demand được dùng trong sizing là **$0.526/GPU-hour tại us-east-1**.

Nguồn: bảng giá EC2 On-Demand của AWS, truy cập ngày [điền ngày tra cứu và URL]. Đây là giá tham chiếu để tính cost, không phải cam kết giá production tại Việt Nam.

### 8.2. GPU hours

Minimum:

`3 GPU x 24 h = 72 GPU-hours/day`.

Peak:

`8 GPU x 24 h = 192 GPU-hours/day`.

### 8.3. Chi phí

Minimum:

`72 x $0.526 = $37.872/day`.

Peak:

`192 x $0.526 = $100.992/day`.

| Chế độ | GPU | GPU-hour/day | Cost/day |
|---|---:|---:|---:|
| Minimum | 3 | 72 | **$37.87** |
| Peak | 8 | 192 | **$100.99** |

Con số trên chỉ tính GPU instance cost, chưa tính CPU, storage, network, load balancer, logging hoặc monitoring.

### 8.4. GPU cost / 1,000 requests

Ở peak 10,000 rps:

`10,000 x 3600 = 36,000,000 requests/hour`.

8 T4:

`8 x $0.526 = $4.208/hour`.

Do đó:

`$4.208 / 36,000 = $0.0001169 / 1,000 requests`.

Tức khoảng:

**$0.000117 / 1,000 requests**, chỉ tính GPU.

### 8.5. Phương án rẻ hơn: Spot

Một phương án rẻ hơn là dùng GPU Spot cho phần capacity không nằm trong đường critical hoặc cho capacity bổ sung khi peak. Giá Spot biến động theo region và thời điểm, và instance có thể bị thu hồi (interruption). Vì chưa có snapshot giá Spot được lưu cùng bài nộp, tôi không đưa một giá Spot cụ thể vào phép tính chính. Capacity tối thiểu phục vụ SLO của băng chuyền vẫn dựa trên GPU On-Demand dedicated; Spot chỉ phù hợp cho burst hoặc workload có thể retry.

**Chi phí CPU chưa được định lượng.** `usd_per_1k_requests` trong `design.yaml` hiện chỉ là chi phí GPU, không phải tổng chi phí hệ thống. Chi phí tầng CPU (278 replica ở peak) chưa tính vì `60 rps/replica` là assumption và chưa chốt loại instance cùng giá CPU. Bảng chi phí ở trên chỉ phản ánh GPU inference.

### 8.6. Phương án tối ưu chi phí tốt hơn về mặt kiến trúc

Ngoài việc đổi loại billing, đòn bẩy lớn nhất của thiết kế hiện tại là preprocessing.

CPU hiện cần:

`278 replicas`.

Nếu benchmark thực tế chứng minh preprocessing có thể tăng từ 60 lên 120 rps/replica, số replica peak sẽ giảm:

`ceil(10000 / (120 x 0.60)) = 139`.

Tức giảm một nửa số CPU replicas.

Vì vậy thứ tự tối ưu tôi ưu tiên là:

1. benchmark preprocessing bằng ảnh camera thật;
2. tối ưu decode/resize;
3. kiểm chứng dynamic batching và `W = 30 ms`;
4. sau đó mới tối ưu loại GPU/billing.

---

## Kết luận

Thiết kế chính của LogiX-VN là:

```text
Peak load:       10,000 rps
SLO:             p95 <= 200 ms

CPU preprocess:  112 min -> 278 peak
GPU inference:   3 min   -> 8 peak
GPU:             NVIDIA T4, dedicated
Batching:        dynamic batch
Scale signal:    queue_depth
Cold start:      40 s (design assumption)
```

Thiết kế hiện tại không khẳng định rằng production chắc chắn CPU-bound hay GPU-bound. S1 cung cấp benchmark inference trên T4 và bằng chứng gián tiếp về CPU-side/overhead cố định mỗi step trong training; S2 cung cấp bằng chứng rằng queue depth là tín hiệu scale hữu ích hơn CPU utilization trong workload mô phỏng. Vì vậy tôi tách CPU preprocessing và GPU inference thành hai tầng độc lập và sizing chúng bằng các capacity assumption riêng. Với các assumption hiện tại, CPU cần 278 replica ở peak còn GPU dynamic batching cần 8. Đây là kết quả sizing, không phải kết luận rằng bottleneck production đã được đo xác nhận. Hai assumption quan trọng nhất cần benchmark lại trước production là `60 rps/replica` cho CPU bằng ảnh camera thật và `2036.273 rps/replica` cho GPU trong inference online có dynamic batching.

Các số `20 trạm`, `2 kiện/s`, `2.5x`, `60 rps CPU`, `224 rps batch-1`, `30 ms` và `40 s cold start` là giả định thiết kế cần validation. Các số `2036.2730854468396 img/s` và `0.29555397599961 s` là evidence từ S1; `1.0 s` và `222.0 s` là evidence từ S2 hỗ trợ lựa chọn scale theo queue.
