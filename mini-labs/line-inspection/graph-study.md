# Why did a smaller model run more slowly?

Exploratory follow-up, specified after profiling the original signed QDQ model. The unprofiled comparison and the original training protocol stay fixed. The signed graph contains 15 INT8 weight tensors. The recorded execution instead shows 14 ordinary Conv events and one QLinearConv event per frame. The two linear conversion operators also account for about 17% of sampled kernel time.

## Proposed graph change

For the pinned opset-17 model only, replace each exclusive sequence of input, kernel and bias dequantization, convolution and output quantization with an explicit QLinearConv. Keep all activation and weight scales. Re-express the signed activation codes by adding 128 to the activation zero points and using the matching unsigned range. Leave signed weights, accumulator bias, nonlinearities and all other layers unchanged. Check zero-point types, bias scaling, tensor uses and channel axes before editing. Verify all 15 sites. This targets CPU dispatch and avoids assuming the runtime will fuse the original pattern. Integer accumulation and rounding in the provider can still change outputs.

## Measurement

Re-use the baseline weights, the original fitted scales, the 460 validation frames, the FP32 cutoff and all four predeclared project checks in [quant-protocol.md](quant-protocol.md). Compare FP32 and the rewritten model in alternating order, recording independent operator profiles too. Do not choose layers or thresholds on development labels. This is a diagnostic second trial after observing development results. It cannot be used as independent confirmation. A faster graph that fails the quality checks is not promoted.

References include the ONNX [QLinearConv](https://onnx.ai/onnx/operators/onnx__QLinearConv.html) and [QuantizeLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) definitions and the [ONNX Runtime quantization guide](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
