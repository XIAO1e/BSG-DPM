## Installation

### Requirements

```bash
pip install -r requirements.txt
```

### Dependencies

- Python >= 3.8
- PyTorch >= 1.12
- PyTorch Lightning >= 1.9
- open_clip_torch
- omegaconf
- einops
- scipy
- numpy
- Pillow

## Dataset Preparation

### EEG Data

Place your preprocessed EEG data in the following structure:

```
data/things-eeg/
├── Preprocessed_data_250Hz_whiten/
│   ├── sub-01/
│   │   ├── train.pt
│   │   └── test.pt
│   ├── sub-02/
│   └── ...
└── Image_set_Resize/
    ├── train_images/
    └── test_images/
```

### MEG Data

```
data/things-meg/
├── Preprocessed_data/
│   ├── sub-01/
│   │   ├── train.pt
│   │   └── test.pt
│   └── ...
└── Image_set_Resize/
```

## Usage

### Training

#### EEG Dataset

```bash
python main_CREAM_NSG.py \
    --config configs/eeg/cibvcl.yaml \
    --output_dir exp_eeg/run1 \
    --gpus 0 \
    --seed 42
```

#### MEG Dataset

```bash
python main_CREAM_NSG.py \
    --config configs/meg/cibvcl.yaml \
    --output_dir exp_meg/run1 \
    --gpus 0 \
    --seed 42
```

### Configuration

Key configuration parameters in YAML files:

```yaml
# Model configuration
z_dim: 1024  # Embedding dimension

# Training configuration
train:
  epochs: 50
  learning_rate: 1e-4
  weight_decay: 1e-4
  
# Geometric consistency
geometric_consistency:
  enable: true
  lambda_align: 1.0
  lambda_compact: 0.1

# Neural semantic geometry
neural_semantic_geometry:
  enable: true
  k_neighbors: 10
  lambda_neighbor: 1.0
  lambda_order: 0.5
  lambda_isomorphism: 0.3
```

## Evaluation Metrics

The framework reports the following metrics:

- **Top-1 Accuracy**: Percentage of correct top-1 predictions
- **Top-5 Accuracy**: Percentage of correct top-5 predictions
- **mAP**: Mean Average Precision
- **Match Similarity**: Average cosine similarity between matched pairs

## Project Structure

```
.
├── base/
│   ├── data_eeg.py              # EEG data loading
│   ├── data_meg.py              # MEG data loading
│   ├── eeg_backbone.py          # Brain signal encoders
│   ├── geometric_consistency.py # Geometric alignment
│   ├── enhanced_geometric_consistency.py
│   ├── neural_semantic_geometry.py  # BSG-DPM
│   ├── learnable_foveation.py   # Attention mechanisms
│   └── utils.py                 # Utility functions
├── configs/
│   ├── eeg/                     # EEG configurations
│   └── meg/                     # MEG configurations
├── preprocess/
│   ├── process_eeg_whiten.py    # EEG preprocessing
│   ├── process_meg.py           # MEG preprocessing
│   └── process_resize.py        # Image preprocessing
├── main_CREAM_NSG.py            # Main training script
└── requirements.txt
```
