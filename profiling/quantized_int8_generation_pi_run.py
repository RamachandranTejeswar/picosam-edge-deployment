from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic(

    model_input  = 'exports/pruned_p30/pruned_p30_best_fp32.onnx',

    model_output = 'exports/pruned_p30/pruned_p30_best_int8_cpu.onnx',

    weight_type  = QuantType.QInt8,

)

print('Done')