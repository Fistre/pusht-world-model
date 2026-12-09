# Third-party notices

| Component | Origin | License |
|---|---|---|
| Wan2.1 image codec | The Wan Team, adapted from NVIDIA rCM at revision `ed3cb14dd936f92cdc9f9381af7369991509b41f`. The included adaptation uses a local PyTorch weight loader. [Source and modifications](data/NOTICE) | [Apache-2.0](data/LICENSE-rcm.txt) |
| Categorical action, reward and continuation heads | Vijaya Bhaskar's Dreamer 4 implementation, revision `7002eed45c228bc04a7fc37883333c62bdd58233`. [Upstream](https://github.com/vijayabhaskar-ev/dreamer_v4/tree/7002eed45c228bc04a7fc37883333c62bdd58233) | [MIT](agent/LICENSE.dreamer-v4) |
| SIGReg isotropic Gaussian regularizer and causal ARPredictor | Lucas Maes' LeWorldModel implementation, revision `8edfeb33`. Adapted with adjacent-frame IDM and D4 equivariance in `expert/jepa.py`. | [MIT](expert/LICENSE.lewm) |

The official Wan2.1 VAE weights are obtained separately from the [Wan2.1 model repository](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B). The [PushT environment](https://github.com/huggingface/gym-pusht) is installed as a dependency. Research sources include [DINO-WM](https://arxiv.org/abs/2411.04983) ([project page](https://dino-wm.github.io/), visual schematic layout adapted in `docs/architecture.tex`), [Distribution Matching Distillation](https://arxiv.org/abs/2311.18828), [Self-Forcing++](https://arxiv.org/abs/2510.02283), [Self Gradient Forcing Plus (SGF+)](https://arxiv.org/abs/2610.10429), and [Conservative Q-Learning](https://github.com/aviralkumar2907/CQL/tree/d67dbe9cf5d2b96e3b462b6146f249b3d6569796).
