import torch, spandrel
m = spandrel.ModelLoader().load_from_file("4x_IllustrationJaNai_V1_ESRGAN_135k.pth").model.eval().half()
torch.onnx.export(m, torch.zeros(1,3,128,128).half(), "esrgan.onnx", input_names=["input"], output_names=["output"], opset_version=17, dynamo=False)
