import pdb
from io import BytesIO

import pandas as pd
from PIL import Image

from draw_bbox import draw_boxes_on_image_bytes

data_path = (
    "/iflytek1/zxfeng/mlfoundations-cua-dev-easyr1-grounding-dataset-30k-not_grounded-SE-GUI-3B-2MP/data/"
    "train-00000-of-00007.parquet"
)
df = pd.read_parquet(data_path)

print(df.head())
image = df["images"][100]
bbox = df["bbox"][100]
img0 = image[0] if not isinstance(image, dict) else image
if isinstance(img0, dict) and "bytes" in img0:
    Image.open(BytesIO(img0["bytes"])).save("image.jpg")
image_with_boxes = draw_boxes_on_image_bytes(image, bbox)
output_path = "image_with_boxes.jpg"

image_with_boxes.save(output_path)
print(f"已保存带框图片到: {output_path}")

pdb.set_trace()
