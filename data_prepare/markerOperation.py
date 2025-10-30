"""
    用于使用marker工具将PDF转化为md格式，更加适合语义分析
"""


from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
from marker.output import text_from_rendered, save_output
import multiprocessing
import torch
import os
import traceback

def pdf2md(pdf_path = r"D:\Personal_Work\Workspace\RAG\knowledges\pdf\运营商白皮书\中国电信5G技术白皮书.pdf", output_dir = r"../knowledges/md/运营商白皮书"):
    output_base_dir = os.path.join(output_dir, "images")
    fname_base = os.path.basename(pdf_path).removesuffix(".pdf")

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 检查是否有可用的 CUDA
    if torch.cuda.is_available():
        print(f"使用 CUDA 设备: {torch.cuda.get_device_name(0)}")
        # 对于 CUDA，我们使用较少的 worker 以避免显存不足
        num_workers = 2  # 每个 worker 大约使用 5GB 显存
    else:
        print("未检测到 CUDA，使用 CPU")
        num_workers = max(1, multiprocessing.cpu_count() // 2)

    images_output_dir = os.path.join(output_base_dir, fname_base)
    print(images_output_dir)
    os.makedirs(images_output_dir, exist_ok=True)

    converter = PdfConverter(
        artifact_dict=create_model_dict(),
        config={
            "workers": num_workers,
            "disable_multiprocessing": False,
            "output_dir": output_dir,
            "image_output_dir": images_output_dir,
            # 新增：调整表格检测参数（根据marker版本可能有差异）
            "table_detection_threshold": 0.8,  # 提高表格检测的置信度阈值（仅高置信度才判定为表格）
            "skip_table_detection": False,  # 不全局关闭表格检测，但提高阈值
            "text_block_merge_threshold": 0.5  # 合并相邻文本块，减少因多列导致的分割
        }
    )

    try:
        input_file = pdf_path
        base_name = os.path.splitext(os.path.basename(input_file))[0]

        # 转换PDF
        rendered = converter(input_file)

        # 保存输出
        save_output(rendered, output_dir, base_name)

        # 获取文本内容
        text, _, images = text_from_rendered(rendered)
        print(text)
        print(f"输出文件保存在: {output_dir}")

    except Exception as e:
        print(f"转换过程中发生错误: {str(e)}")


        print(traceback.format_exc())  # 打印详细错误信息



if __name__ == '__main__':
    base_dir = r"D:\Personal_Work\Workspace\RAG\knowledges\pdf\运营商白皮书"
    output_dir = r"../knowledges/md/运营商白皮书"
    file_names = os.listdir(base_dir)
    file_paths = [os.path.join(base_dir, i) for i in file_names]
    for file_path in file_paths:
        pdf2md(pdf_path=file_path, output_dir=output_dir)
