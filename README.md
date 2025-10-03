# Bill Extractor Web Application
Extract Information from Bill Image.\
Input the participants you want to split bills with.\
The result is displayed in a table format.



https://github.com/user-attachments/assets/737eefdd-c255-44bd-921c-2afc070fc2a1

# How to run code
* Install dependencies
  ```bash
  pip install -r requirements.txt
  ```
* Run streamlit
  ```bash
  streamlit run app/app.py
  ```

# Result Example
The extraction result is displayed in a table format, where the **final_total column** shows how much each person must **pay**.\
The **final_total column** is repetitive, it is NOT accumulative.\
Below is an example of the result.

![screenshot](image/screenshot.png)

# Analysis: Donut vs Qwen2-VL

## Overview

This analysis compares two state-of-the-art vision-language models for receipt processing: Donut (Document Understanding Transformer) and Qwen2-VL (Qwen Vision-Language Model). Both models are designed to extract structured information from document images, but they differ in architecture, training methodology, and performance characteristics.

## Model Architectures

### Donut (Document Understanding Transformer)
- **Architecture**: Vision Encoder-Decoder model
- **Components**: Swin Transformer encoder + BART decoder
- **Training**: Pre-trained on document images with text sequences
- **Specialization**: Document understanding and visual question answering
- **Fine-tuning**: Can be fine-tuned on specific document types (e.g., receipts, invoices)

### Qwen2-VL (Qwen Vision-Language Model)
- **Architecture**: Large multimodal language model
- **Components**: Vision encoder + Large Language Model decoder
- **Training**: Trained on massive multimodal datasets
- **Specialization**: General vision-language understanding with instruction following
- **Capabilities**: Can handle complex reasoning and structured output generation

## Performance Comparison

### Accuracy
| Metric | Donut | Qwen2-VL |
|--------|-------|----------|
| Text Recognition | High | Very High |
| Layout Understanding | High | Very High |
| Number Extraction | Medium-High | High |
| Structured Output | Medium | Very High |
| Context Understanding | Medium | High |

### Speed and Efficiency
- **Donut**:
  - Faster inference on document-specific tasks
  - Lower computational requirements
  - Better for real-time applications
  - Smaller model size (<1B parameters)

- **Qwen2-VL**:
  - Slower inference due to larger model size
  - Higher computational requirements
  - More resource-intensive
  - Larger model size (~7B parameters)

### Data Requirements
- **Donut**: Requires fine-tuning on specific document types for optimal performance
- **Qwen2-VL**: Zero-shot or few-shot capable with good performance out-of-the-box

## Computational Requirements

### Donut:
- **GPU memory**: ~4-8GB
- **Processing time**: ~1-3 seconds per receipt
- **API costs**: Lower

### Qwen2-VL:
- **GPU memory**: ~16-24GB
- **Processing time**: ~5-15 seconds per receipt
- **API costs**: Higher

## Conclusion

Both models offer strong capabilities for receipt processing, but serve different needs. Donut provides efficient, specialized document understanding with lower resource requirements, while Qwen2-VL offers superior accuracy and flexibility at the cost of higher computational demands. The choice depends on specific application requirements, resource constraints, and accuracy needs.

For production-grade application, Qwen2-VL may provide better accuracy in extracting item details and prices, while Donut offers faster processing for high-volume scenarios.