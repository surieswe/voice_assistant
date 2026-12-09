# QLoRA Fine-Tuning Experiment

## Model
Qwen/Qwen2.5-3B-Instruct

## Training Method
QLoRA (4-bit NF4 quantization + LoRA)

## Hardware
Google Colab Tesla T4 GPU

## Dataset
- Training examples: 40
- Validation examples: 5
- Test examples: 5

## LoRA Configuration
- Rank: 16
- Alpha: 32
- Dropout: 0.05
- Target modules: q_proj, k_proj, v_proj, o_proj,
  gate_proj, up_proj, down_proj

## Training Configuration
- Epochs: 3
- Learning rate: 0.0002
- Batch size: 1
- Gradient accumulation: 4
- Optimizer: paged_adamw_8bit
- Training steps: 30

## Training Results
- Training loss: 0.827842
- Validation loss: 1.790282
- Training time: 131.79 seconds

## Evaluation
- Held-out test examples: 5
- Initial semantic assessment: 5/5 correct
- Base model versus QLoRA: Identical answers on all
  five comparison questions.

## Conclusion
QLoRA training, adapter saving, and adapter reloading
were successful.

However, the evaluation did not demonstrate an improvement
over the original base model. The adapter remains an
experimental artifact and is not approved for production
integration pending broader evaluation.
