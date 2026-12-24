# Tài liệu Phân tích & Thiết kế Hướng đối tượng (OOP)

## 1. Xác định bài toán, tác nhân và đặc tả Use Case (6 Use Case)

### Tác nhân (Actors)
1. **Người dùng cuối (End User / Image Engineer)**: Chọn preset hoặc bộ lọc đơn lẻ/chuỗi xử lý, cung cấp ảnh đầu vào (`.pgm`, `.png`, `.jpg`) hoặc dùng ảnh mẫu, xem thông tin ảnh và kết quả xử lý.
2. **Quản trị cấu hình / Lập trình viên (Developer / Configurator)**: Chỉnh sửa tham số mặc định trong `config/settings.json` hoặc mở rộng thêm bộ lọc (`IImageFilter`) và Decorator mới (`FilterDecorator`).

### Đặc tả Use Case khớp với phương thức trong `ImageProcessingController` (`src/controller/processing_controller.py`)

| Mã UC | Tên Use Case | Tác nhân | Phương thức Controller tương ứng |
| --- | --- | --- | --- |
| **UC-01** | Chạy Pipeline Preset (Gaussian+Sobel, Canny, Morph Denoise, Sharpen+Edges) | End User | `ImageProcessingController.handle_preset_request(request: ProcessingRequest)` |
| **UC-02** | Áp dụng một bộ lọc đơn lẻ (Gaussian, Box, Sharpen, Sobel, Canny, Laplacian, Erosion, Dilation, Opening, Closing) | End User | `ImageProcessingController.apply_single_filter(filter_name, params, input_path, output_path)` |
| **UC-03** | Xây dựng & chạy Pipeline tùy chỉnh kèm ROI / Threshold / Timing Decorator | End User | `ImageProcessingController.run_custom_pipeline(filter_names, input_path, output_path, roi, threshold)` |
| **UC-04** | Kiểm tra thông tin & thống kê ảnh (`width`, `height`, `channels`, `min/max`) | End User | `ImageProcessingController.inspect_image_info(input_path)` |
| **UC-05** | Xem danh sách Preset và Bộ lọc khả dụng | End User | `ImageProcessingController.list_available_presets_and_filters()` |
| **UC-06** | Tạo và lưu ảnh mẫu thử nghiệm | End User / Tester | `ImageProcessingController.generate_sample_image(width, height, output_path)` |

---

## 2. Phân tích các lớp thực thể (10+ lớp) và ý nghĩa thuộc tính từ code

| Lớp thực thể | Thuộc tính chính trong code | Ý nghĩa |
| --- | --- | --- |
| `ImageBuffer` | `_width`, `_height`, `_channels`, `_data` | Kích thước ảnh, số kênh màu (`1/3/4`), ma trận pixel 3 chiều `[y][x][c]` kiểu `float` được che giấu hoàn toàn (`private`). |
| `Kernel` | `_weights`, `_width`, `_height` | Ma trận trọng số nhân chập 2D và kích thước lẻ (`width`, `height`). |
| `StructuringElement` | `_mask`, `_width`, `_height` | Mặt nạ nhị phân (`0/1`) xác định lân cận cho phép toán hình thái học. |
| `ConvolutionFilter` | `_kernel`, `_border_mode`, `_clamp_output`, `_filter_name` | Mặt nạ nhân chập, chiến lược xử lý biên (`CLAMP/ZERO/REFLECT`), cờ giới hạn `[0, 255]`, tên bộ lọc. |
| `GaussianBlurFilter` | `_kernel_size`, `_sigma` | Kích thước cửa sổ lọc và độ lệch chuẩn $\sigma$ của phân phối Gaussian 2D. |
| `SobelEdgeFilter` | `_border_mode`, `_clamp_output`, `_conv_x`, `_conv_y` | Hai bộ lọc `ConvolutionFilter` theo trục $G_x, G_y$ để tính biên độ và hướng gradient. |
| `CannyEdgeFilter` | `_low_threshold`, `_high_threshold`, `_smoother`, `_sobel` | Ngưỡng kép (thấp/cao), bộ làm mịn `GaussianBlurFilter` và bộ tính gradient `SobelEdgeFilter`. |
| `LaplacianEdgeFilter` | `_use_diagonals`, `_conv` | Cờ chọn lân cận 4 hoặc 8 hướng và bộ nhân chập đạo hàm bậc 2. |
| `MorphologicalOperator` | `_se`, `_border_mode` | Phần tử cấu trúc `StructuringElement` và chế độ xử lý biên. |
| `FilterDecorator` | `_wrapped_filter` | Tham chiếu tới `IImageFilter` được bọc để bổ sung hành vi động. |
| `ImageProcessingPipeline` | `_pipeline_name`, `_stages` | Tên chuỗi xử lý và danh sách tuần tự các `IImageFilter`. |
| `StageMetrics` / `PipelineResult` | `stage_index`, `filter_name`, `duration_ms`, `min_intensity`, `max_intensity`, `output`, `total_duration_ms` | Chỉ số đo lường từng bước và kết quả cuối cùng của Pipeline. |

---

## 3. Đặc tả Quy tắc nghiệp vụ (Business Rules) cài đặt trực tiếp trong code

1. **BR-01 (Tính hợp lệ của `ImageBuffer`)**: `width > 0`, `height > 0`, `channels in {1, 3, 4}`. Mọi truy cập ngoài biên `[0, width) x [0, height)` ném `IndexError` (`ImageBuffer.__init__`, `_validate_coords`).
2. **BR-02 (Kích thước lẻ của mặt nạ)**: `Kernel` và `StructuringElement` bắt buộc có `width`, `height` dương và lẻ (`width % 2 == 1`) để có tâm đối xứng xác định (`Kernel.__init__`, `StructuringElement.__init__`).
3. **BR-03 (Ngưỡng kép Canny)**: `0 <= low_threshold <= high_threshold` (`CannyEdgeFilter.__init__`).
4. **BR-04 (Tham số Gaussian)**: `kernel_size` lẻ dương và `sigma > 0` (`GaussianBlurFilter.__init__`).
5. **BR-05 (Bảo toàn ngoài vùng ROI)**: `RegionOfInterestDecorator` yêu cầu `width > 0, height > 0`; chỉ ghi đè pixel nằm trong hình chữ nhật `(x, y, w, h)` và giữ nguyên pixel ngoài vùng (`RegionOfInterestDecorator.__init__`, `apply`).
6. **BR-06 (Không gán cứng đường dẫn & xử lý ngoại lệ an toàn)**: Đường dẫn cấu hình mặc định tính động theo `Path(__file__).resolve().parents[2] / "config" / "settings.json"`; tầng Controller bọc `try...except` trả về `ProcessingResponse(success=False, message=...)`.

---

## 4. Kiến trúc phân tầng (MVC / 3-Layer) & Ranh giới hệ thống

```
[ View Layer ]        src/view/console_view.py (ConsoleView - Chỉ nhập/xuất & hiển thị ASCII)
      │  gọi ProcessingRequest / nhận ProcessingResponse
      ▼
[ Controller Layer ]  src/controller/processing_controller.py (ImageProcessingController - Điều phối 6 Use Case)
      │  ủy quyền xử lý nghiệp vụ & I/O
      ▼
[ Service Layer ]     src/service/processing_service.py, src/service/image_io.py
      │  sử dụng thực thể & mẫu thiết kế qua IImageFilter
      ▼
[ Domain / Model ]    src/model/ (ImageBuffer, Kernel, IImageFilter, Filters) + src/patterns/ (Decorator, Pipeline)
```

---

## 5. Sơ đồ lớp UML (14 lớp - Đồng bộ với code)

```mermaid
classDiagram
    class ImageBuffer {
        -int _width
        -int _height
        -int _channels
        -list _data
        +get_pixel(x, y, channel) float
        +set_pixel(x, y, value, channel) void
        +get_pixel_clamped(x, y, channel) float
        +clone() ImageBuffer
        +to_grayscale() ImageBuffer
        +clamp(min_val, max_val) ImageBuffer
        +normalize(low, high) ImageBuffer
    }

    class Kernel {
        -list _weights
        -int _width
        -int _height
        +get(ky, kx) float
        +normalized() Kernel
    }

    class StructuringElement {
        -list _mask
        -int _width
        -int _height
        +active_offsets() list
        +square(size)$ StructuringElement
        +cross(size)$ StructuringElement
    }

    class IImageFilter {
        <<interface>>
        +name() str*
        +apply(image: ImageBuffer) ImageBuffer*
    }

    class ConvolutionFilter {
        -Kernel _kernel
        -BorderMode _border_mode
        +apply(image: ImageBuffer) ImageBuffer
    }

    class GaussianBlurFilter {
        -int _kernel_size
        -float _sigma
        -_build_kernel(size, sigma)$ Kernel
    }

    class BaseEdgeDetector {
        <<abstract>>
        +apply(image: ImageBuffer) ImageBuffer
        #_detect_edges(gray: ImageBuffer) ImageBuffer*
    }

    class SobelEdgeFilter {
        -ConvolutionFilter _conv_x
        -ConvolutionFilter _conv_y
        +compute_gradients(gray: ImageBuffer) tuple
        #_detect_edges(gray: ImageBuffer) ImageBuffer
    }

    class CannyEdgeFilter {
        -float _low_threshold
        -float _high_threshold
        -GaussianBlurFilter _smoother
        -SobelEdgeFilter _sobel
        #_detect_edges(gray: ImageBuffer) ImageBuffer
    }

    class LaplacianEdgeFilter {
        -bool _use_diagonals
        -ConvolutionFilter _conv
        #_detect_edges(gray: ImageBuffer) ImageBuffer
    }

    class MorphologicalOperator {
        <<abstract>>
        -StructuringElement _se
        #_reduce_neighborhood(values: list) float*
        +apply(image: ImageBuffer) ImageBuffer
    }

    class ErosionFilter {
        #_reduce_neighborhood(values: list) float
    }

    class DilationFilter {
        #_reduce_neighborhood(values: list) float
    }

    class FilterDecorator {
        <<abstract>>
        -IImageFilter _wrapped_filter
        +apply(image: ImageBuffer) ImageBuffer
    }

    class TimingLoggingFilterDecorator {
        -float _last_duration_ms
        +apply(image: ImageBuffer) ImageBuffer
    }

    class ThresholdFilterDecorator {
        -float _threshold
        +apply(image: ImageBuffer) ImageBuffer
    }

    class ImageProcessingPipeline {
        -list~IImageFilter~ _stages
        +add_stage(stage: IImageFilter) ImageProcessingPipeline
        +execute(image: ImageBuffer) PipelineResult
        +apply(image: ImageBuffer) ImageBuffer
    }

    IImageFilter <|.. ConvolutionFilter
    IImageFilter <|.. BaseEdgeDetector
    IImageFilter <|.. MorphologicalOperator
    IImageFilter <|.. FilterDecorator
    IImageFilter <|.. ImageProcessingPipeline

    ConvolutionFilter <|-- GaussianBlurFilter
    BaseEdgeDetector <|-- SobelEdgeFilter
    BaseEdgeDetector <|-- CannyEdgeFilter
    BaseEdgeDetector <|-- LaplacianEdgeFilter
    MorphologicalOperator <|-- ErosionFilter
    MorphologicalOperator <|-- DilationFilter
    FilterDecorator <|-- TimingLoggingFilterDecorator
    FilterDecorator <|-- ThresholdFilterDecorator

    ConvolutionFilter *-- Kernel
    MorphologicalOperator *-- StructuringElement
    CannyEdgeFilter *-- GaussianBlurFilter
    CannyEdgeFilter *-- SobelEdgeFilter
    FilterDecorator o-- IImageFilter : wraps
    ImageProcessingPipeline o-- IImageFilter : stages
    IImageFilter ..> ImageBuffer : processes
```

---

## 6. Sơ đồ tuần tự (Sequence Diagrams - Khớp thứ tự gọi hàm thực tế)

### Sơ đồ 1: UC-01 Chạy Preset `gaussian_sobel` qua MVC & Pipeline + Decorator
```mermaid
sequenceDiagram
    actor User
    participant View as ConsoleView
    participant Ctrl as ImageProcessingController
    participant IO as ImageIOService
    participant Svc as ImageProcessingService
    participant Pipe as ImageProcessingPipeline
    participant Dec as TimingLoggingFilterDecorator
    participant Gauss as GaussianBlurFilter
    participant Sobel as SobelEdgeFilter

    User->>View: Chọn preset "gaussian_sobel"
    View->>Ctrl: handle_preset_request(ProcessingRequest)
    Ctrl->>IO: create_sample_image(24, 24) / load()
    IO-->>Ctrl: ImageBuffer
    Ctrl->>Svc: build_preset_pipeline("gaussian_sobel", log_sink)
    Svc-->>Ctrl: ImageProcessingPipeline
    Ctrl->>Svc: run_pipeline(image, pipeline)
    Svc->>Pipe: execute(image)
    Pipe->>Dec: apply(image) [Stage 0]
    Dec->>Gauss: apply(image)
    Gauss-->>Dec: smoothed_buffer
    Dec-->>Pipe: smoothed_buffer (+log thời gian)
    Pipe->>Dec: apply(smoothed_buffer) [Stage 1]
    Dec->>Sobel: apply(smoothed_buffer)
    Sobel-->>Dec: edge_buffer
    Dec-->>Pipe: edge_buffer (+log thời gian)
    Pipe-->>Svc: PipelineResult
    Svc-->>Ctrl: PipelineResult
    Ctrl-->>View: ProcessingResponse
    View-->>User: In StageMetrics, Logs & ASCII Preview
```

### Sơ đồ 2: UC-03 Chạy Custom Pipeline kết hợp `RegionOfInterestDecorator` & `CannyEdgeFilter`
```mermaid
sequenceDiagram
    participant Ctrl as ImageProcessingController
    participant Svc as ImageProcessingService
    participant Pipe as ImageProcessingPipeline
    participant ROI as RegionOfInterestDecorator
    participant Canny as CannyEdgeFilter
    participant Gauss as GaussianBlurFilter
    participant Sobel as SobelEdgeFilter

    Ctrl->>Svc: build_custom_pipeline(["canny"], roi=(2,2,16,16))
    Svc-->>Ctrl: ImageProcessingPipeline
    Ctrl->>Svc: run_pipeline(image, pipeline)
    Svc->>Pipe: execute(image)
    Pipe->>ROI: apply(image)
    ROI->>Canny: apply(image)
    Canny->>Gauss: apply(gray)
    Gauss-->>Canny: smoothed
    Canny->>Sobel: compute_gradients(smoothed)
    Sobel-->>Canny: (gx, gy, mag, angles)
    Canny->>Canny: _non_max_suppression() + _hysteresis_thresholding()
    Canny-->>ROI: edge_map
    ROI-->>Pipe: merged_buffer (chỉ cập nhật vùng ROI)
    Pipe-->>Svc: PipelineResult
```

---

## 7. Đánh giá Design Pattern & Thực hành mở rộng

- **Decorator Pattern** giúp gắn thêm đo thời gian (`TimingLoggingFilterDecorator`), chuẩn hóa (`NormalizationFilterDecorator`), vùng ROI (`RegionOfInterestDecorator`) hoặc nhị phân hóa (`ThresholdFilterDecorator`) mà **không sửa bất kỳ dòng nào** của `GaussianBlurFilter`, `SobelEdgeFilter`, `CannyEdgeFilter`.
- **Pipeline Pattern (+ Builder)** cho phép ghép nối linh hoạt nhiều `IImageFilter` thành quy trình xử lý chuẩn hóa, đồng thời `ImageProcessingPipeline` tự cài đặt `IImageFilter` nên có thể lồng Pipeline con vào Pipeline cha.
- **Thực hành mở rộng thực tế đã cài đặt**:
  1. Thêm bộ lọc mới `LaplacianEdgeFilter` kế thừa `BaseEdgeDetector` (không sửa `SobelEdgeFilter` hay `ImageProcessingPipeline`).
  2. Thêm Decorator mới `ThresholdFilterDecorator` kế thừa `FilterDecorator` và tích hợp ngay vào `ImageProcessingService.build_custom_pipeline()`.

---

## 8. Kịch bản Demo

1. Chạy `python3 main.py --demo` để xem kết quả 4 preset (`gaussian_sobel`, `canny_edges`, `morph_denoise`, `sharpen_edges`) trên ảnh mẫu.
2. Chạy tệp thực thi đóng gói `./dist/imgproc.pyz --preset canny_edges --input samples/sample_shapes.pgm --output /tmp/out_canny.pgm`.
3. Chạy `python3 -m unittest discover -s tests -v` để xác nhận toàn bộ **24 test case** đều `OK`.
