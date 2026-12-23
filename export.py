# pip install torch spandrel onnx ; run next to the .pth
import torch, spandrel, onnx, numpy as np
from onnx import numpy_helper as nh, helper as h

def int8w(inp,out):
    # int8 per-channel weights, dequantized at run time; maths stays float32
    m=onnx.load(inp); g=m.graph; keep=[]; dq=[]
    for t in g.initializer:
        w=nh.to_array(t)
        if w.ndim!=4: keep.append(t); continue
        s=np.maximum(np.abs(w).max((1,2,3))/127,1e-12).astype(np.float32)
        q=np.round(w/s[:,None,None,None]).astype(np.int8)
        keep+=[nh.from_array(q,t.name+"_q"),nh.from_array(s,t.name+"_s"),nh.from_array(np.zeros(len(s),np.int8),t.name+"_z")]
        dq.append(h.make_node("DequantizeLinear",[t.name+"_q",t.name+"_s",t.name+"_z"],[t.name],axis=0))
    del g.initializer[:]; g.initializer.extend(keep)
    n=dq+list(g.node); del g.node[:]; g.node.extend(n)
    onnx.checker.check_model(m); onnx.save(m,out)
m = spandrel.ModelLoader().load_from_file("4x_IllustrationJaNai_V1_ESRGAN_135k.pth").model.eval()
torch.onnx.export(m, torch.zeros(1,3,64,64), "fp32.onnx", input_names=["input"], output_names=["output"], opset_version=17, dynamo=False)
int8w("fp32.onnx", "esrgan.onnx")
