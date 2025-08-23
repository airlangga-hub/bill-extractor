import streamlit as st
import pandas as pd
from PIL import Image
import torch
from transformers import DonutProcessor, VisionEncoderDecoderModel
import re

# Initialize session state for model caching
@st.cache_resource
def load_donut_model():
    """Load Donut model and processor with caching"""
    processor = DonutProcessor.from_pretrained("naver-clova-ix/donut-base-finetuned-cord-v2")
    model = VisionEncoderDecoderModel.from_pretrained("naver-clova-ix/donut-base-finetuned-cord-v2")
    return processor, model

def process_image(image):
    """Process image using Donut model"""
    processor, model = load_donut_model()

    # Prepare decoder input
    decoder_input_ids = processor.tokenizer(
        "<s_cord-v2>", add_special_tokens=False
    ).input_ids
    decoder_input_ids = torch.tensor(decoder_input_ids).unsqueeze(0)

    # Process image
    pixel_values = processor(image, return_tensors="pt").pixel_values

    # Generate output
    generation_output = model.generate(
        pixel_values,
        decoder_input_ids=decoder_input_ids,
        max_length=model.decoder.config.max_position_embeddings,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
        use_cache=True,
        num_beams=1,
        bad_words_ids=[[processor.tokenizer.unk_token_id]],
        return_dict_in_generate=True,
    )

    # Decode output
    decoded_sequence = processor.batch_decode(generation_output.sequences)[0]
    decoded_sequence = decoded_sequence.replace(processor.tokenizer.eos_token, "").replace(processor.tokenizer.pad_token, "")
    return processor.token2json(decoded_sequence)

def is_likely_menu_item(item_dict):
    """Filter out non-menu items"""
    cnt_str = item_dict.get('cnt', '')
    cnt_digits = re.sub(r'\D', '', cnt_str)
    try:
        quantity = int(cnt_digits) if cnt_digits else 0
    except ValueError:
        quantity = 0

    price_str = item_dict.get('price', '')
    price_digits = re.sub(r'[^\d.]', '', price_str)
    try:
        price = float(price_digits) if price_digits else 0.0
    except ValueError:
        price = 0.0

    if quantity <= 0 or quantity > 1000:
        return False
    if price <= 0 or price > 1000:
        return False
    if ':' in item_dict.get('price', ''):
        return False

    name = item_dict.get('nm', '').strip().lower()
    if len(name) < 3 or name in ['table']:
        return False

    return True

def process_bill(bill_dict, participants):
    """Process bill data and assign items to participants"""
    if 'menu' not in bill_dict:
        return pd.DataFrame()

    items = bill_dict['menu']

    subtotal_str = bill_dict['sub_total']['subtotal_price'] if 'subtotal_price' in bill_dict['sub_total'] else '0'
    total_str = bill_dict['total']['total_price'] if 'total_price' in bill_dict['total'] else '0'

    subtotal_digits = re.sub(r'[^\d.]', '', subtotal_str)
    subtotal_amount = float(subtotal_digits) if subtotal_digits else 0.0

    total_digits = re.sub(r'[^\d.]', '', total_str)
    total_amount = float(total_digits) if total_digits else 0.0

    extras = total_amount - subtotal_amount

    processed_items = []
    for item in items:
        if not is_likely_menu_item(item):
            continue

        name = item['nm'].strip()
        quantity_str = item['cnt']
        quantity_digits = re.sub(r'\D', '', quantity_str)
        quantity = int(quantity_digits) if quantity_digits else 0

        price_str = item['price']
        price_digits = re.sub(r'[^\d.]', '', price_str)
        total_item_price = float(price_digits) if price_digits else 0.0
        price_per_item = total_item_price / quantity if quantity > 0 else 0

        processed_items.append({
            'name': name,
            'quantity': quantity,
            'price_per_item': price_per_item,
            'total_price': total_item_price
        })

    if not processed_items:
        return pd.DataFrame(columns=['name', 'quantity', 'price_per_item', 'total_price', 'person'])

    # Assign items to participants (round-robin)
    for i, item in enumerate(processed_items):
        person_idx = i % len(participants)
        item['person'] = participants[person_idx]

    df = pd.DataFrame(processed_items)

    # Calculate person totals
    person_item_totals = df.groupby('person')['total_price'].sum()
    extra_per_person = extras / len(participants) if participants else 0
    person_final_totals = person_item_totals + extra_per_person

    df['final_total'] = df['person'].map(person_final_totals)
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
    "Upload receipt (JPG, PNG, PDF):",
    type=["jpg", "jpeg", "png", "pdf"]
)

if uploaded_file and participants:
    with st.spinner("Processing receipt..."):
        try:
            # Handle PDF files
            if uploaded_file.type == "application/pdf":
                import pdf2image
                images = pdf2image.convert_from_bytes(uploaded_file.read())
                image = images[0]  # Process first page
            else:
                image = Image.open(uploaded_file)

            # Display uploaded image
            st.image(image, caption="Uploaded Receipt", use_container_width=True)

            # Process image
            data_dict = process_image(image)

            # Process bill
            df = process_bill(data_dict, participants)

            if df.empty:
                st.warning("No valid menu items found in the receipt")
            else:
                # Display results
                st.subheader("Split Results")
                st.dataframe(df.style.format({
                    'price_per_item': '${:.2f}',
                    'total_price': '${:.2f}',
                    'final_total': '${:.2f}'
                }), hide_index=True)

        except Exception as e:
            st.error(f"Error processing receipt: {str(e)}")
elif uploaded_file:
    st.info("Please enter participant names")
else:
    st.info("Please upload a receipt and enter participant names")