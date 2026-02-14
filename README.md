# Image Edit Project

本项目旨在处理地球化学原始数据图片，通过 AI 和图像处理算法提取线条，并将其转换为矢量数据（GeoJSON 和 Shapefile）。

## Python 文件说明

### 1. `main.py`
**核心主程序**。包含了整个处理流程的完整实现。

*   **主要功能**：
    *   定义了所有核心工具函数 (`qwen_image_edit_tool`, `opencv_binarize_contour_tool`, `image_to_geojson_tool`, `geojson_to_shp_tool`)。
    *   实现了批量处理逻辑：遍历 `data/地球化学/01-原始数据` 目录下的所有图片。
    *   执行完整的处理管线：
        1.  **Step 1**: 使用 Qwen VL Max 模型去除网格线。
        2.  **Step 2**: 使用 OpenCV 进行二值化和轮廓提取。
        3.  **Step 3**: 再次使用 Qwen VL Max 修复断裂线条。
        4.  **Step 4 & 5**: 将最终图像转换为矢量数据（生成原始版本和 Chaikin 平滑版本）。
*   **使用方法**：直接运行 `python main.py` 即可启动批量处理任务。

### 2. `organize_results.py`
**结果整理脚本**。用于整理 `result` 文件夹中的输出文件。

*   **主要功能**：
    *   扫描 `result` 目录。
    *   将散乱的输出文件（`.png`, `.geojson`, `.shp` 等）移动到以源图片名命名的子文件夹中。
    *   保持输出目录的整洁有序。
*   **使用方法**：运行 `python organize_results.py` 进行文件归档。

### 3. `extract_only.py`
**独立提取工具**。仅执行从图片到矢量的转换步骤。

*   **主要功能**：
    *   跳过前期的 AI 处理步骤（去网格、修复线条）。
    *   直接读取指定的二值化/处理后的图片文件。
    *   调用 `image_to_geojson_tool` 和 `geojson_to_shp_tool` 生成矢量文件。
*   **适用场景**：当你已经有了处理好的线条图，只想进行矢量化转换时使用。
*   **注意**：脚本内部硬编码了输入文件路径，使用前需修改 `main` 函数中的 `image_path`。

## 依赖说明
请确保已安装 `requirements.txt` 中列出的所有依赖库，并配置好 `.env` 文件中的 API Key。
