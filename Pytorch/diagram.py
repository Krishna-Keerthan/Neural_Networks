import torch
from graphviz import Digraph
import os
os.environ["PATH"] += os.pathsep + r"C:\Program Files\Graphviz\bin"

def draw_autograd(root_tensor, format='svg', rankdir='LR'):
    dot = Digraph(format=format, graph_attr={'rankdir': rankdir})
    visited = set()

    def get_name(obj):
        if isinstance(obj, torch.Tensor):
            shape = tuple(obj.shape)
            return f"Tensor {shape}\nreq_grad={obj.requires_grad}"
        return type(obj).__name__

    def traverse(fn):
        if fn is None or fn in visited:
            return
        visited.add(fn)
        
        uid = str(id(fn))
        # Highlight leaf tensor accumulators vs intermediate math ops
        if hasattr(fn, 'variable'):
            var = fn.variable
            label = f"Leaf Tensor {tuple(var.shape)}\ndata={var.detach().numpy().round(2)}"
            if var.grad is not None:
                label += f"\ngrad={var.grad.numpy().round(2)}"
            dot.node(uid, label=label, shape='record', style='filled', fillcolor='lightblue')
        else:
            dot.node(uid, label=type(fn).__name__, shape='box', style='rounded,filled', fillcolor='lightyellow')

        # Traverse inputs to this operation
        if hasattr(fn, 'next_functions'):
            for next_fn, _ in fn.next_functions:
                if next_fn is not None:
                    dot.edge(str(id(next_fn)), uid)
                    traverse(next_fn)

    # Start from the root output tensor
    root_uid = str(id(root_tensor))
    dot.node(root_uid, label=get_name(root_tensor), shape='record', style='filled', fillcolor='lightgreen')
    
    if root_tensor.grad_fn is not None:
        dot.edge(str(id(root_tensor.grad_fn)), root_uid)
        traverse(root_tensor.grad_fn)

    return dot