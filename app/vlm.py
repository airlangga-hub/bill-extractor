from PIL import Image
import outlines
import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from rich import print

model_name = "Qwen/Qwen2-VL-7B-Instruct"
model_class = Qwen2VLForConditionalGeneration

model = outlines.models.transformers_vision(
    model_name,
    model_class=model_class,
    model_kwargs={
        "device_map": "auto",
        "torch_dtype": torch.bfloat16
    },
    processor_kwargs={
        "device": "cuda" if torch.cuda.is_available() else "cpu"
    }
)

def load_and_resize_image(image_path, max_size=1024):
    image = Image.open(image_path)

    width, height = image.size

    scale = min(max_size / width, max_size / height)

    if scale < 1:
        new_width = int(scale * width)
        new_height = int(scale * height)
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)

    return image

image = load_and_resize_image("/Users/angga/Desktop/Personal PROJECTS/bill-extractor/image/2024-04-08-20.26.03-scaled.jpg")

class Item(BaseModel):
    name: str
    quantity: Optional[int]
    price_per_unit: Optional[float]
    total_price: Optional[float]

class ReceiptSummary(BaseModel):
    store_name: str
    store_address: str
    store_number: Optional[int]
    items: List[Item]
    tax: Optional[float]
    total: Optional[float]
    date: Optional[str] = Field(pattern=rf'\d{4}-\d{2}-\d{2}')
    payment_method: Literal["cash", "credit", "debit", "check", "other"]

receipt_summary_generator = outlines.generate.json(
    model,
    ReceiptSummary,
    sampler=outlines.samplers.greedy()
)

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": image
            },
            {"type": "text", "text": f"""You are an expert at extracting information from receipts. Please extract the information from the receipt. Be as detailed as possible. Missing or misreporting information is a crime!

            Return the information in the following JSON schema:
            {ReceiptSummary.model_json_schema()}
            """}
        ]
    }
]

processor = AutoProcessor.from_pretrained(model_name)
text = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

# print(text)

receipt_summary = receipt_summary_generator(text, [image])
# print(receipt_summary)