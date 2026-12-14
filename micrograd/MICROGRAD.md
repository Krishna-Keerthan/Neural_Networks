# 🧠 micrograd (Built From Scratch with Andrej)

My from-scratch implementation of Andrej Karpathy’s scalar-valued autograd engine and neural network library—built to truly understand backpropagation instead of blindly calling `loss.backward()` in PyTorch and hoping for the best.

## 📂 What's Inside

* `micrograd_engine.py` — The `Value` class: reverse-mode autodiff, topological sorting, and a lot of chain-rule humility.
* `micrograd_nn.py` — `Neuron`, `Layer`, and `MLP` classes built purely on top of scalar `Value` objects.
* `micrograd_workplace.ipynb` — Scratchpad for training toy MLPs, visualizing computation graphs, and watching loss go down (eventually).

## 🐛 Bugs I Survived Along the Way

Building this from scratch meant learning every classic autograd pitfall the hard way:
1. **Attaching `_backward` to `self` instead of `out`** — Wondered why gradients stayed `0.0` while I politely overwrote the wrong node's closure.
2. **Forgetting to zero gradients (`p.grad = 0.0`)** — Accidentally invented gradient accumulation on step 1 and watched my loss explode into orbit.
3. **Feeding the original input `s` into every layer of `MLP`** — Built a 3-layer network where layers 2 and 3 completely ignored layer 1.
4. **Generator expressions instead of lists (`(...)` vs `[...]`)** — Tried multiplying a Python generator by a float and discovered new `TypeError`s.

## 🙏 Credits

Guided by Andrej Karpathy’s legendary [Neural Networks: Zero to Hero](https://youtube.com) lecture and the original [karpathy/micrograd](https://github.com) repo.
