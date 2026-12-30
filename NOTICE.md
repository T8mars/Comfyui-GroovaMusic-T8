# GroovaMusic · T8star

This repository contains a local research integration by T8star for the Producer checkpoint.

GroovaMusic materials are copyright © 2026 Ant Group. All rights reserved. The GroovaMusic Academic Research License limits their use to non-commercial academic research. The original terms, attribution and third-party notices are reproduced in full.

- [Inference code and third-party notices](t8groova/GROOVAMUSIC-LICENSE.txt) from [inclusionAI/GroovaMusic at 6689926](https://github.com/inclusionAI/GroovaMusic/blob/66899265f9ca97b04ef64fa3e4f9509c6efd1efd/LICENSE.txt)
- [Producer model terms](t8groova/MODEL-LICENSE.txt) from [inclusionAI/GroovaMusic at e8be8fe](https://huggingface.co/inclusionAI/GroovaMusic/blob/e8be8feaf4056f5411bed72fd510f0a5ba0390f0/LICENSE.txt)

T8star implemented a separate local loader, attention blocks, cache management, sampling loop, decoder, integration and examples. Compared with the published architecture, this implementation can group projections, reuse time embeddings and optionally replay the flow estimator. These changes are by T8star. This is an independent project. No endorsement is implied.

Weights, tokenizer data, upstream examples and Python environments are distributed separately by their respective providers. Nothing here grants broader rights in the upstream materials. Respect the rights in your own inputs and outputs. Do not offer a music generation service, deploy in production, use commercially or use outputs to train other AI models. The narrow exceptions in section 3(d) of the upstream terms apply.
