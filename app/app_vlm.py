import streamlit as st
import pandas as pd
from PIL import Image
import outlines
import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
import re

# Initialize session state for model caching
@st.cache_resource
def load_model():
    """Load Qwen2-VL model with caching"""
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

    processor = AutoProcessor.from_pretrained(model_name)
    return model, processor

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

def load_and_resize_image(image_path, max_size=1024):
    """Load and resize image to max_size while maintaining aspect ratio"""
    if isinstance(image_path, Image.Image):
        image = image_path
    else:
        image = Image.open(image_path)

    width, height = image.size

    scale = min(max_size / width, max_size / height)

    if scale < 1:
        new_width = int(scale * width)
        new_height = int(scale * height)
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)

    return image

def process_receipt(image):
    """Process receipt image and extract information using Qwen2-VL"""
    model, processor = load_model()

    # Resize image
    resized_image = load_and_resize_image(image)

    # Create messages for the model
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": resized_image
                },
                {"type": "text", "text": f"""You are an expert at extracting information from receipts. Please extract the information from the receipt. Be as detailed as possible. Missing or misreporting information is a crime!

Return the information in the following JSON schema:
{ReceiptSummary.model_json_schema()}
"""}
            ]
        }
    ]

    # Apply chat template
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Generate receipt summary
    receipt_summary_generator = outlines.generate.json(
        model,
        ReceiptSummary,
        sampler=outlines.samplers.greedy()
    )

    receipt_summary = receipt_summary_generator(text, [resized_image])
    return receipt_summary

def process_bill(receipt_data, participants):
    """Process bill data and assign items to participants"""
    if not receipt_data.items:
        return pd.DataFrame()

    # Extract items from receipt
    processed_items = []
    for item in receipt_data.items:
        if item.name and (item.total_price or item.price_per_unit):
            processed_items.append({
                'name': item.name,
                'quantity': item.quantity or 1,
                'price_per_item': item.price_per_unit or (item.total_price / item.quantity if item.total_price and item.quantity else item.total_price or 0),
                'total_price': item.total_price or (item.price_per_unit * item.quantity if item.price_per_unit and item.quantity else 0)
            })

    if not processed_items:
        return pd.DataFrame(columns=['name', 'quantity', 'price_per_item', 'total_price', 'person'])

    df = pd.DataFrame(processed_items)

    # Assign items to participants (round-robin)
    for i, item in df.iterrows():
        person_idx = i % len(participants)
        df.at[i, 'person'] = participants[person_idx]

    # Calculate person totals
    person_item_totals = df.groupby('person')['total_price'].sum()
    tax_per_person = (receipt_data.tax or 0) / len(participants) if participants else 0

    # Add tax to each person's total
    for person in participants:
        person_total = person_item_totals.get(person, 0) + tax_per_person
        df.loc[df['person'] == person, 'final_total'] = person_total

    return df

# Streamlit UI
st.title("🧾 Receipt Splitter")
st.markdown("Upload a receipt image and split costs among participants")

# Participants input
participants_input = st.text_input(
    "Enter participant names (comma-separated):",
    "Alice, Bob, Charlie"
)
participants = [p.strip() for p in participants_input.split(",") if p.strip()]

# File uploader
uploaded_file = st.file_uploader(
    "Upload receipt (JPG, PNG):",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file and participants:
    col1, col2 = st.columns(2)

    with col1:
        with st.spinner("Processing receipt..."):
            try:
                # Load image
                image = Image.open(uploaded_file)

                # Display uploaded image
                st.image(image, caption="Uploaded Receipt", use_container_width=True)

                # Process receipt
                receipt_data = process_receipt(image)

                # Display receipt information
                st.subheader("Receipt Information")
                st.write(f"**Store:** {receipt_data.store_name}")
                st.write(f"**Address:** {receipt_data.store_address}")
                if receipt_data.date:
                    st.write(f"**Date:** {receipt_data.date}")
                if receipt_data.total:
                    st.write(f"**Total:** ${receipt_data.total:.2f}")
                if receipt_data.tax:
                    st.write(f"**Tax:** ${receipt_data.tax:.2f}")
                st.write(f"**Payment Method:** {receipt_data.payment_method}")

            except Exception as e:
                st.error(f"Error processing receipt: {str(e)}")

    with col2:
        if 'receipt_data' in locals():
            try:
                # Process bill
                df = process_bill(receipt_data, participants)

                if df.empty:
                    st.warning("No valid items found in the receipt")
                else:
                    # Display results
                    st.subheader("Split Results")

                    # Format the dataframe for display
                    display_df = df[['name', 'quantity', 'price_per_item', 'total_price', 'person']].copy()
                    display_df = display_df.style.format({
                        'price_per_item': '${:.2f}',
                        'total_price': '${:.2f}'
                    })

                    st.dataframe(display_df, hide_index=True)

                    # Show person totals
                    st.subheader("Person Totals")
                    person_totals = df.groupby('person').agg({
                        'total_price': 'sum'
                    }).round(2)

                    # Add tax to each person
                    tax_per_person = (receipt_data.tax or 0) / len(participants) if participants else 0
                    person_totals['tax'] = tax_per_person
                    person_totals['total_with_tax'] = person_totals['total_price'] + person_totals['tax']

                    person_totals_display = person_totals.style.format({
                        'total_price': '${:.2f}',
                        'tax': '${:.2f}',
                        'total_with_tax': '${:.2f}'
                    })

                    st.dataframe(person_totals_display)

                    # Download button for results
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="Download Results as CSV",
                        data=csv,
                        file_name="receipt_split_results.csv",
                        mime="text/csv"
                    )

            except Exception as e:
                st.error(f"Error processing bill: {str(e)}")
elif uploaded_file:
    st.info("Please enter participant names")
else:
    st.info("Please upload a receipt and enter participant names")