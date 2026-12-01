# S1 · STACK

Môi trường đo: Kaggle · GPU: Tesla T4 (15360 MiB) · MSSV: 2A202603662  
Nguồn số liệu: `results/env.json`

## Chuỗi stack, từ phần cứng đến framework

| Tầng | Phiên bản / giá trị | Vai trò |
|---|---|---|
| GPU (phần cứng) | Tesla T4, 15360 MiB | Phần cứng tính toán song song, thực hiện các phép tính tensor trên GPU và cung cấp 15 GB VRAM cho workload. |
| Compute capability | 7.5 (`sm_75`) | Phiên bản kiến trúc của GPU; xác định tập lệnh/kernel và các khả năng phần cứng mà mã CUDA có thể sử dụng trên T4. |
| Driver NVIDIA | 580.178.04 | Lớp phần mềm điều khiển GPU từ hệ điều hành; cung cấp giao diện để CUDA runtime giao tiếp với GPU và quyết định phiên bản CUDA tối đa mà driver hỗ trợ. |
| CUDA runtime (do wheel PyTorch mang theo) | 13.0 (`torch_cuda`) | Các thư viện runtime CUDA mà PyTorch sử dụng để gọi và thực thi các kernel CUDA thông qua driver; được đóng gói cùng wheel PyTorch `cu130`. |
| cuDNN | 92700 (9.27.0) | Thư viện các kernel deep learning được tối ưu sẵn, chẳng hạn convolution và pooling, mà PyTorch có thể gọi khi chạy trên GPU. |
| PyTorch | 2.11.0+cu130 | Framework chính để xây dựng và chạy tensor, autograd và workload CUDA; hậu tố `cu130` cho biết wheel được build cho CUDA 13.0. |
| torchvision | 0.26.0+cu130 | Thư viện bổ trợ cho PyTorch, cung cấp mô hình và các phép biến đổi/xử lý ảnh như ResNet-18. |
| Python / OS | Python 3.13.16, Linux 6.18.55+ (x86_64, 4 CPU) | Môi trường thực thi mã ứng dụng và pipeline, bao gồm Python runtime và hệ điều hành Linux. |

### Sơ đồ chuỗi

```text
GPU Tesla T4
    ↓
Compute Capability 7.5 (sm_75)
    ↓
NVIDIA Driver 580.178.04
    ↓
CUDA Runtime 13.0
    ↓
cuDNN 9.27.0
    ↓
PyTorch 2.11.0+cu130
    ↓
torchvision 0.26.0+cu130
    ↓
Python 3.13.16 / Linux 6.18.55+
    ↓
pipeline.py / mã ứng dụng
```

## Câu 1. Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi nằm ở tầng nào?

Nếu wheel PyTorch mang CUDA runtime mới hơn mức CUDA mà NVIDIA driver hỗ trợ, các tầng **CUDA runtime và NVIDIA driver không tương thích**. Có thể gặp lỗi như `CUDA driver version is insufficient for CUDA runtime version`, hoặc `torch.cuda.is_available()` trả về `False` kèm cảnh báo rằng NVIDIA driver quá cũ.

Lỗi nằm ở **tầng driver**, cụ thể là driver không đủ mới để hỗ trợ CUDA runtime mà wheel PyTorch yêu cầu; không phải do GPU bị hỏng và cũng không phải do bản thân PyTorch không chạy được.

Với môi trường của tôi, driver NVIDIA là `580.178.04` và CUDA runtime của wheel PyTorch là `13.0` (`cu130`), nên hai tầng này tương thích và workload có thể chạy trên Tesla T4.

Cách xử lý nếu gặp lỗi là **nâng cấp NVIDIA driver** để hỗ trợ runtime cần dùng, hoặc cài một wheel PyTorch được build với phiên bản CUDA runtime thấp hơn, phù hợp với driver hiện có.

## Câu 2. Image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?

GPU của tôi có **compute capability 7.5 (`sm_75`)**, trong khi image chỉ chứa mã CUDA được build cho **`sm_90`**, thuộc kiến trúc GPU mới hơn. Mã `sm_90` không thể chạy trực tiếp trên GPU `sm_75`.

Khi chạy, có thể gặp lỗi như:

```text
no kernel image is available for execution on the device
```

hoặc PyTorch cảnh báo rằng `sm_75` không tương thích với bản cài đặt hiện tại.

Nguyên nhân nằm ở **tầng mã CUDA được build trong image**: image không chứa kernel binary phù hợp với kiến trúc `sm_75` của T4. PTX có thể được JIT cho GPU mới hơn trong một số trường hợp, nhưng không thể dùng để biên dịch ngược từ kiến trúc mới xuống GPU cũ hơn.

Cách xử lý là build image với target architecture có **`sm_75`**, hoặc sử dụng bản PyTorch đã được build sẵn cho nhiều kiến trúc GPU trong đó có `sm_75`.
