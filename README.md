# Holographic Language

A prototype exploring a highly compressed intermediate "holographic" language utilizing VQ-VAE for embedding quantization and LoRA fine-tuning for LLMs. This project aims to encode and decode entire ideas/concepts into discrete tokens mapped into an LLM's vocabulary space.

## Architecture

The project is structured into three continuous phases:

1.  **Semantic Embedding & Quantization (Encoder)**
    - Uses Sentence-Transformers (`all-MiniLM-L6-v2`) to capture deep, dense semantic meaning from text contexts.
    - Compresses the continuous embeddings generated from these documents into a dense, low-dimensional space using a **PyTorch Autoencoder (VQ-VAE)**. The continuous vectors mapping the text strings are reduced down into discrete tokens, called `Holo-Tokens`.
    - This generates a dynamic codebook where similar concepts map to the same `Holo-Token`.

2.  **LLM Decoding (Supervised Fine-Tuning)**
    - Adds the `8192` `Holo-Tokens` to the `Qwen2.5-14B-Instruct` vocabulary.
    - Utilizes `Unsloth` to perform memory-efficient PEFT/LoRA training on `embed_tokens` and `lm_head` layers alongside query/attention matrices to introduce the `Holo-Tokens` effectively into the network logic layer.
    - Feeds the model tuples of: `<|HOLO-XXXX|>` -> `Rich Text Output`. 
    - Teaches the language model to deterministically unspool dense ideas stored into individual tokens.

## Running the Prototype

**Prerequisites**
- Requirements located in `requirements.txt`. Recommend using a virtual environment.
- Hardware: Requires a GPU for training/inferencing models effectively.

**Scripts**

*   `src/dataset.py`: Handles downloading the `ag_news` experimental dataset and organizing tests.
*   `src/encoder.py`: Implements the Vector Quantized Variational Autoencoder (VQ-VAE). Defines the discrete encoding loop that compresses context representations into single ID tokens.
*   `src/train.py`: Trains the LoRA adapter on `Qwen2.5-14B` to accept Holo-Tokens.
*   `src/inference.py`: Interactive inference sequence loop for decoding tests.
*   `src/test_run.py`: Contains an executable script for end-to-end processing—evaluating encoding the dataset to single context pieces and pushing tests through the fully adapted pipeline sequentially.

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.
