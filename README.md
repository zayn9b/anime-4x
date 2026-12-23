# Anime 4x

4x anime upscaler that runs in the browser (iOS Safari, WebGPU with WASM fallback).

Model: `esrgan.onnx` is an ONNX conversion (INT8 weights, float32 math, 64px tiles) of [4x IllustrationJaNai V1 ESRGAN](https://openmodeldb.info/models/4x-IllustrationJaNai-V1-ESRGAN) by the-database, licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Non-commercial use only.

Rebuild it with `export.py`. Self-check: open `index.html?test`.
