# Pipeline mô hình EfficientNet-B3 + FastMetaKAN + RKAN

README này mô tả pipeline tổng quan được cài đặt trong `fastmetakan_feat7_rkan_feat7.py`.

## 1. Mục tiêu

Pipeline huấn luyện một mô hình phân loại ảnh lá trà dựa trên EfficientNet-B3. Mô hình gốc được mở rộng bằng hai thành phần chính:

- `FastMetaKANConv`: thay thế một số lớp depthwise convolution ở stage cuối của EfficientNet-B3.
- `RKAN_Block`: bọc lại stage cuối để bổ sung nhánh residual KAN.

Ý tưởng tổng quát là giữ sức mạnh trích xuất đặc trưng của EfficientNet-B3 pretrained, sau đó tăng khả năng biểu diễn phi tuyến ở tầng đặc trưng sâu bằng KAN-based convolution và residual KAN.

## 2. Dữ liệu đầu vào

Dữ liệu được đọc bằng `torchvision.datasets.ImageFolder` từ thư mục:

```text
data/teaLeafBD
```

Cấu trúc thư mục cần có dạng:

```text
data/teaLeafBD/
├── class_1/
│   ├── image_001.jpg
│   └── ...
├── class_2/
│   ├── image_001.jpg
│   └── ...
└── ...
```

Tên thư mục con chính là tên nhãn lớp. Pipeline tự động lấy `class_names` từ `ImageFolder`.

## 3. Tiền xử lý và chia dữ liệu

Ảnh được resize/crop về kích thước `300 x 300`, tương ứng với cấu hình mặc định của EfficientNet-B3.

Tập train dùng augmentation:

- `RandomResizedCrop(300, scale=(0.7, 1.0))`
- `RandomHorizontalFlip`
- `RandomRotation(20)`
- `ColorJitter`
- `Normalize` theo mean/std ImageNet

Tập validation dùng biến đổi ổn định:

- `Resize((300, 300))`
- `Normalize` theo mean/std ImageNet

Dữ liệu được chia train/validation bằng `train_test_split` với:

- `val_size = 0.2`
- `random_seed = 42`
- `stratify = targets`

Do đó, tỉ lệ lớp được giữ tương đối cân bằng giữa train và validation.

## 4. Kiến trúc mô hình

Backbone chính là:

```text
EfficientNet-B3 pretrained ImageNet
```

Pipeline chỉnh sửa backbone theo các bước sau.

### 4.1. Thay depthwise convolution bằng FastMetaKANConv

Trong `model.features[7]`, script tìm các depthwise spatial convolution, tức các lớp `Conv2d` có:

```text
kernel_size != 1x1
groups == in_channels == out_channels
```

Sau đó thay 2 depthwise convolution cuối được chọn bởi `depthwise_index = [1, 0]` bằng `MetaFastConvKAN`.

`MetaFastConvKAN` là wrapper tương thích giao diện `Conv2d`, bên trong dùng:

- `FastMetaKANConv2DLayer`
- `HyperNetwork`
- embedding học được cho từng kết nối convolution

Thay vì học trực tiếp toàn bộ kernel convolution theo cách thông thường, lớp này dùng hypernetwork để sinh trọng số KAN convolution từ embedding. Output của lớp gồm hai nhánh:

- nhánh base convolution sau activation `SiLU`
- nhánh spline convolution dựa trên RBF basis

Hai nhánh được cộng lại để tạo output cuối.

### 4.2. Bọc stage cuối bằng RKAN

Sau khi thay convolution trong `features[7]`, stage này được đưa vào `RKAN_Block`:

```text
RKAN_Block(
    stage=features[7],
    in_channels=232,
    out_channels=384,
    stride=1,
    reduce_ratio=2,
    is_last_stage=True,
    zero_init_residual=True
)
```

Sau đó `model.features` được dựng lại theo thứ tự:

```text
features[0]
features[1]
features[2]
features[3]
features[4]
features[5]
features[6]
RKAN(features[7])
features[8]
```

### 4.3. Classifier

Classifier gốc của EfficientNet-B3 được thay bằng head tuyến tính:

```text
Dropout(p=0.3)
Linear(in_features, num_classes)
```

Số lớp đầu ra được lấy tự động từ số thư mục class trong dataset.

## 5. Loss, optimizer và scheduler

Loss chính:

```text
CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
```

`class_weights` được tính từ phân bố lớp trong tập train để giảm ảnh hưởng của mất cân bằng dữ liệu.

Optimizer là `AdamW` với 3 nhóm tham số:

| Nhóm tham số | Learning rate |
|---|---:|
| Backbone + classifier + RKAN | `1e-4` |
| HyperNetwork của MetaFastConvKAN | `1e-4` |
| Embedding của MetaFastConvKAN | `1e-3` |

Scheduler:

```text
CosineAnnealingLR(T_max=epochs)
```

Pipeline hỗ trợ AMP khi chạy trên CUDA thông qua `torch.amp.autocast` và `GradScaler`.

## 6. Adversarial training tùy chọn

Script có hàm tạo nhiễu FGSM:

```text
fgsm_perturbation(...)
```

Mặc định:

```text
epsilon = 0.0
adv_prob = 0.5
```

Vì `epsilon = 0.0`, adversarial training mặc định đang tắt. Nếu đặt `epsilon > 0`, mỗi batch có xác suất `adv_prob` được thay bằng ảnh đã perturb theo hướng gradient của loss.

Ảnh sau perturb được clamp về miền hợp lệ sau chuẩn hóa ImageNet.

## 7. Quy trình huấn luyện

Với mỗi epoch:

1. Chạy train trên `train_loader`.
2. Tính `train_loss`, `train_acc`, `train_macro_f1`.
3. Chạy validation trên `val_loader`.
4. Tính `val_loss`, `val_acc`, `val_macro_f1`.
5. Cập nhật scheduler.
6. Lưu checkpoint cuối epoch.
7. Nếu `val_macro_f1` tốt nhất từ trước đến nay, lưu checkpoint tốt nhất.

Tiêu chí chọn mô hình tốt nhất là:

```text
Validation Macro-F1
```

## 8. Checkpoint và resume

Thư mục lưu mặc định:

```text
checkpoints/fastmetakan_feat7_rkan_feat7
```

Các checkpoint chính:

```text
best_last_fastmetakan_rkan_linearfc_efficientnetb3_train_val.pt
last_last_fastmetakan_rkan_linearfc_efficientnetb3_train_val.pt
```

Checkpoint lưu:

- epoch hiện tại
- `model_state_dict`
- `optimizer_state_dict`
- `scheduler_state_dict`
- `scaler_state_dict`
- best macro-F1
- lịch sử loss/accuracy/F1
- cấu hình FastMetaKAN
- cấu hình RKAN
- cấu hình classifier
- thông tin class và kích thước split

Mặc định `resume = True`. Khi chạy lại, script ưu tiên resume từ checkpoint `last`. Nếu không có `last`, script fallback sang checkpoint `best`.

## 9. Đánh giá và file đầu ra

Sau khi train xong, script load lại checkpoint tốt nhất và đánh giá trên validation set.

Các chỉ số được tính:

- Accuracy
- Macro-F1
- Weighted-F1
- Precision/Recall/F1 theo từng lớp
- Confusion matrix
- Classification report

Các file được lưu vào `save_dir`:

```text
train_val_summary.csv
train_val_per_label_metrics.csv
train_val_confusion_matrix.csv
train_val_predictions.csv
train_val_confusion_matrix.png
train_val_accuracy.png
train_val_loss.png
```

Ý nghĩa từng file:

| File | Nội dung |
|---|---|
| `train_val_summary.csv` | Tổng kết best epoch, loss, accuracy, macro-F1, weighted-F1 |
| `train_val_per_label_metrics.csv` | Precision/Recall/F1/support cho từng lớp |
| `train_val_confusion_matrix.csv` | Ma trận nhầm lẫn dạng bảng |
| `train_val_predictions.csv` | Nhãn thật và nhãn dự đoán cho từng mẫu validation |
| `train_val_confusion_matrix.png` | Heatmap confusion matrix |
| `train_val_accuracy.png` | Đường cong train/validation accuracy |
| `train_val_loss.png` | Đường cong train/validation loss |

## 10. Cấu hình mặc định quan trọng

| Tham số | Giá trị |
|---|---:|
| `image_size` | `300` |
| `epochs` | `20` |
| `train_batch_size` | `32` |
| `eval_batch_size` | `32` |
| `lr` | `1e-4` |
| `weight_decay` | `1e-4` |
| `label_smoothing` | `0.1` |
| `classifier_dropout` | `0.3` |
| `pretrained` | `True` |
| `metaconv_grid_size` | `3` |
| `metaconv_embedding_dim` | `1` |
| `metaconv_hidden_dim` | `32` |
| `metaconv_lr_h` | `1e-4` |
| `metaconv_lr_e` | `1e-3` |
| `rkan_reduce_ratio` | `2` |
| `epsilon` | `0.0` |

## 11. Cách chạy

Từ thư mục project:

```bash
python fastmetakan_feat7_rkan_feat7.py
```

Trước khi chạy, cần đảm bảo:

- dữ liệu đã nằm trong `data/teaLeafBD`
- các module helper tồn tại: `metakan_helper`, `rkan_helper`
- môi trường đã cài PyTorch, torchvision, scikit-learn, pandas, matplotlib, seaborn, tqdm

## 12. Tóm tắt pipeline

```text
ImageFolder dataset
        |
        v
Train/validation stratified split
        |
        v
Augmentation + normalization
        |
        v
EfficientNet-B3 pretrained
        |
        v
Replace depthwise convs in features[7] with MetaFastConvKAN
        |
        v
Wrap modified features[7] with RKAN_Block
        |
        v
Dropout + Linear classifier
        |
        v
Train with weighted CE + label smoothing + AdamW
        |
        v
Select best checkpoint by validation Macro-F1
        |
        v
Evaluate best model and export metrics/plots
```
