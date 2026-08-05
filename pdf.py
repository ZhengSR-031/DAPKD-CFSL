"""PNG 批量转 PDF 工具。

用于把指定文件夹中的 PNG 图像统一转换为 PDF，方便论文或报告插图。
"""

# 下面保留的是单文件转换示例，当前脚本实际使用 convert_pngs_to_pdfs 批处理。
# from PIL import Image
#
# def png_to_pdf(png_path, pdf_path):
#     image = Image.open(png_path)
#     image.convert('RGB').save(pdf_path)
#
# png_to_pdf("L:\OriginLab\png\HU.png", "L:\OriginLab\png\HU.pdf")

import os
from PIL import Image


def convert_pngs_to_pdfs(folder_path):
    """遍历文件夹，将其中所有 PNG 文件转换为同名 PDF。"""

    # 获取文件夹内所有 PNG 文件。
    for file_name in os.listdir(folder_path):
        if file_name.lower().endswith(".png"):
            png_path = os.path.join(folder_path, file_name)
            pdf_path = os.path.join(folder_path, file_name.rsplit(".", 1)[0] + ".pdf")

            # 打开 PNG，并转换为 RGB 后保存为 PDF。
            image = Image.open(png_path)
            image.convert('RGB').save(pdf_path)
            print(f"已转换: {png_path} -> {pdf_path}")


# 指定需要批量转换的文件夹路径。
folder = "C:/Users/Zheng Sirui/Pictures/tsne"
convert_pngs_to_pdfs(folder)
