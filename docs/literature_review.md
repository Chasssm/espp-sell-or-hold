# Literature review

| Source | Role in this study |
|---|---|
| [BenchStreet](https://github.com/puffinsoft/benchstreet/tree/4c5e7c0d2c520788b908125ca0e6abad0deb5dd9) | Architectural reference for the MLP and two-layer 1D-CNN. Implement original PyTorch classifiers. Its example scripts fit the scaler before the split, so use our chronological pipeline. |
| [Shi et al., Kronos (2025 preprint)](https://arxiv.org/abs/2508.02739) | Financial OHLCVA tokenization and autoregressive forecasting. Primary foundation-model experiments use mini zero-shot and predictor-only fine-tuning. Small is optional. |
| [Ansari et al., Chronos (2024)](https://arxiv.org/abs/2403.07815) | Background on using probabilistic time-series forecasts. |
| [Das et al., TimesFM (2024 revision)](https://arxiv.org/abs/2310.10688) | Background on direct use of a pretrained time-series decoder. |
| [Woo et al., Moirai (2024)](https://arxiv.org/abs/2402.02592) | Background on multi-frequency and multivariate forecasting. |

Use the [authors' official Kronos repository](https://github.com/shiyu-coder/Kronos), [mini](https://huggingface.co/NeoQuasar/Kronos-mini) with [Tokenizer-2k](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-2k), and optionally [small](https://huggingface.co/NeoQuasar/Kronos-small) with [Tokenizer-base](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base). Record exact revisions, artifact licenses, and checkpoint-level data evidence before running either pairing. The documented June 2024 cutoff is paper-level evidence. The paper lists daily NASDAQ and NYSE data, so earlier exposure to the targets and peers is possible. GEV's short standalone history still overlaps April through June 2024. Symbol membership and checkpoint-specific cutoffs remain unresolved. [Dataset and evaluation appendices](https://arxiv.org/html/2508.02739v1)

Phase 2 incorporates original pipeline code. BenchStreet and Kronos are MIT-licensed references. Preserve the applicable upstream copyright and permission notices with any substantial source copied in a later phase. Record model and tokenizer provenance alongside results, and keep weights and market snapshots out of Git.
