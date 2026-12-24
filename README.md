# Ứng dụng Xử lý Ảnh số Hướng đối tượng (OOP Digital Image Processing)

Ứng dụng xử lý ảnh số thiết kế theo chuẩn **Lập trình Hướng đối tượng (OOP)** với kiến trúc **MVC / 3-Layer**, tích hợp **Bộ lọc nhân chập (Convolution)**, **Phát hiện biên (Sobel, Canny)**, **Biến đổi hình thái (Erosion, Dilation, Opening, Closing)** cùng hai mẫu thiết kế **Decorator Pattern** và **Pipeline Pattern**.

## Bảng ánh xạ 5 phần theo chuẩn môn học OOP

| STT | Thành phần | Mô tả thiết kế & Nguyên lý OOP | Package / Class / Phương thức cài đặt |
| --- | --- | --- | --- |
| 1 | **Phân hệ / Module 1.0** | Đóng gói dữ liệu ảnh (`ImageBuffer`), mặt nạ (`Kernel`, `StructuringElement`), trừu tượng hóa bộ lọc (`IImageFilter`) và lớp nền (`ConvolutionFilter`, `MorphologicalOperator`). Áp dụng **Encapsulation**, **Abstraction**, **SRP**, **DIP**. | `src/model/image_buffer.py` (`ImageBuffer`: `get_pixel`, `set_pixel`, `clone`, `to_grayscale`, `clamp`, `normalize`), `src/model/kernel.py` (`Kernel`, `StructuringElement`), `src/model/interfaces.py` (`IImageFilter.apply`), `src/model/filters/convolution.py` (`ConvolutionFilter`), `src/model/filters/morphology.py` (`MorphologicalOperator`) |
| 2 | **Phân hệ / Module 1.1** | Mở rộng từ 1.0 bằng **Kế thừa (Inheritance)** và **Đa hình (Polymorphism)**, **OCP**, **LSP**. Các lớp con ghi đè phương thức sinh kernel, phát hiện biên hoặc phép toán lân cận. | `GaussianBlurFilter`, `BoxBlurFilter`, `SharpenFilter` (kế thừa `ConvolutionFilter`); `BaseEdgeDetector` -> `SobelEdgeFilter`, `CannyEdgeFilter` (override `_detect_edges`); `ErosionFilter`, `DilationFilter`, `OpeningFilter`, `ClosingFilter` (kế thừa `MorphologicalOperator`, override `_reduce_neighborhood` / `apply`) |
| 3 | **Design Pattern 1: Decorator Pattern** | Gắn thêm hành vi động (đo thời gian & log, chuẩn hóa cường độ, xử lý vùng ROI) cho `IImageFilter` tại runtime mà không sửa code lớp gốc. | `src/patterns/decorator.py`: Component `IImageFilter`, Base Decorator `FilterDecorator`, Concrete Decorators: `TimingLoggingFilterDecorator`, `NormalizationFilterDecorator`, `RegionOfInterestDecorator` |
| 4 | **Design Pattern 2: Pipeline Pattern (+ Builder)** | Kết nối tuần tự các `IImageFilter` thành chuỗi xử lý; đầu ra `ImageBuffer` của bước $i$ là đầu vào của bước $i+1$. `ImageProcessingPipeline` cũng cài đặt `IImageFilter` (Composite). | `src/patterns/pipeline.py`: `ImageProcessingPipeline` (`add_stage`, `insert_stage`, `remove_stage`, `execute`, `apply`), `StageMetrics`, `PipelineResult`, `PipelineBuilder` |
| 5 | **Kiến trúc đóng gói (MVC / 3-Layer) & Kiểm thử** | Tách biệt tầng **Model** (`src/model`, `src/patterns`), **Service** (`src/service`), **Controller** (`src/controller`), **View** (`src/view`), file cấu hình và bộ **Unit Test** bằng `unittest`. | `config/settings.json`, `pyproject.toml`, `main.py`, `tests/test_image_buffer.py`, `tests/test_filters_polymorphism.py`, `tests/test_patterns.py`, `tests/test_mvc_integration.py` |

## Sơ đồ lớp (Mermaid)

```mermaid
classDiagram
    class ImageBuffer {
        -int _width
        -int _height
        -int _channels
        -list _data
        +get_pixel(x, y, channel) float
        +set_pixel(x, y, value, channel)
        +to_grayscale() ImageBuffer
        +clone() ImageBuffer
    }

    class IImageFilter {
        <<interface>>
        +name() str
        +apply(image: ImageBuffer) ImageBuffer
    }

    class ConvolutionFilter {
        -Kernel _kernel
        -BorderMode _border_mode
        +apply(image: ImageBuffer) ImageBuffer
    }

    class GaussianBlurFilter
    class SobelEdgeFilter
    class CannyEdgeFilter
    class MorphologicalOperator {
        <<abstract>>
        -StructuringElement _se
        #_reduce_neighborhood(values) float*
        +apply(image: ImageBuffer) ImageBuffer
    }
    class ErosionFilter
    class DilationFilter

    class FilterDecorator {
        <<abstract>>
        -IImageFilter _wrapped_filter
        +apply(image: ImageBuffer) ImageBuffer
    }
    class TimingLoggingFilterDecorator
    class NormalizationFilterDecorator
    class RegionOfInterestDecorator

    class ImageProcessingPipeline {
        -list~IImageFilter~ _stages
        +add_stage(stage: IImageFilter)
        +execute(image: ImageBuffer) PipelineResult
        +apply(image: ImageBuffer) ImageBuffer
    }

    IImageFilter <|.. ConvolutionFilter
    ConvolutionFilter <|-- GaussianBlurFilter
    IImageFilter <|.. SobelEdgeFilter
    IImageFilter <|.. CannyEdgeFilter
    IImageFilter <|.. MorphologicalOperator
    MorphologicalOperator <|-- ErosionFilter
    MorphologicalOperator <|-- DilationFilter

    IImageFilter <|.. FilterDecorator
    FilterDecorator o--> IImageFilter : wraps
    FilterDecorator <|-- TimingLoggingFilterDecorator
    FilterDecorator <|-- NormalizationFilterDecorator
    FilterDecorator <|-- RegionOfInterestDecorator

    IImageFilter <|.. ImageProcessingPipeline
    ImageProcessingPipeline o--> IImageFilter : stages
    IImageFilter ..> ImageBuffer : processes
```

## Chạy chương trình & Unit Test

```bash
# Chạy toàn bộ 21 Unit Test
python3 -m unittest discover -s tests -v

# Chạy demo 4 preset pipeline trên ảnh mẫu 24x24
python3 main.py --demo

# Chạy chế độ menu tương tác MVC
python3 main.py
```
