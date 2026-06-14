from onnxruntime.quantization import quantize_dynamic, QuantType
import os

model_fp32 = 'sq_drl_agent.onnx'
model_quant = 'sq_drl_agent_quantized.onnx'

print(f"Loading FP32 model: {model_fp32}...")

# Apply Dynamic Quantization
quantize_dynamic(
    model_input=model_fp32,
    model_output=model_quant,
    weight_type=QuantType.QUInt8
)

print(f"Success! Quantized model saved as: {model_quant}")

# Compare file sizes to prove the efficiency gain for your report!
size_fp32 = os.path.getsize(model_fp32) / 1024
size_quant = os.path.getsize(model_quant) / 1024
print(f"Original Size: {size_fp32:.2f} KB")
print(f"Quantized Size: {size_quant:.2f} KB")