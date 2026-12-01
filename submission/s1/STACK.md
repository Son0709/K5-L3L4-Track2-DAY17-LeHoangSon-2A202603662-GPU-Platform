# S1 · STACK

Môi trường đo: Kaggle · GPU: Tesla T4 (15360 MiB) · MSSV: 2A202603662
Nguồn số liệu: `results/env.json`

## Chuỗi stack, từ phần cứng đến framework

Điền từng tầng từ `results/env.json` và nói mỗi tầng làm gì.

| Tầng | Phiên bản / giá trị | Vai trò |
|---|---|---|
| GPU (phần cứng) | Tesla T4, 15360 MiB | |
| Compute capability | 7.5 (sm_75) | |
| Driver NVIDIA | 580.178.04 | |
| CUDA runtime (do wheel PyTorch mang theo) | 13.0 (torch_cuda) | |
| cuDNN | 92700 (9.27.0) | |
| PyTorch | 2.11.0+cu130 | |
| torchvision | 0.26.0+cu130 | |
| Python / OS | Python 3.13.16, Linux 6.18.55+ (x86_64, 4 CPU) | |

Sơ đồ chuỗi (vẽ tay hoặc ASCII):

```

```

## Câu 1. Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi nằm ở tầng nào?

## Câu 2. Image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?
