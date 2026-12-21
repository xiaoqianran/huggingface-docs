# backends/onnx

Handler file for choosing the correct version of ONNX Runtime, based on the environment:
  - When running in node, we use `onnxruntime-node` (`onnxruntime-web` is not bundled).
  - When running in the browser, we use `onnxruntime-web` (`onnxruntime-node` is not bundled).

This module is not directly exported, but can be accessed through the environment variables:
```javascript
import { env } from '@huggingface/transformers';
console.log(env.backends.onnx);
```

## Constants

### `Tensor` : `typeof Tensor`

The Tensor class of the ONNX Runtime in use. It is taken from that runtime rather than imported from
`onnxruntime-common`, because ONNX Runtime's builds bundle their own copy of `onnxruntime-common`:
with a second copy, tensors created here fail the runtime's `instanceof` checks (see `isONNXTensor`).

## Type Definitions

### ONNXExecutionProviders

_Type:_ `InferenceSession.ExecutionProviderConfig`

### Using quantized models (dtypes)
https://huggingface.co/docs/transformers.js/guides/dtypes.md
