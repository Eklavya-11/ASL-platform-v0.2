# Uni-Sign Dataset Sources

As Uni-Sign evolves from a live data collection tool to a platform trained on curated, large-scale datasets, it's important to document the sources of the datasets we intend to use.

## Recommended Public Datasets

### 1. Kaggle Synthetic ASL Alphabet
- **Name**: Synthetic ASL Alphabet
- **Description**: A comprehensive dataset containing over 120,000 synthetic labeled images of ASL fingerspelling.
- **Supported Sign Language**: ASL (American Sign Language)
- **Size**: ~120,000 images
- **License**: Unknown/Public Domain (Kaggle)
- **Download Link**: [Kaggle - Synthetic ASL Alphabet](https://www.kaggle.com/datasets/lexset/synthetic-asl-alphabet)
- **Intended Usage**: Initial PointNet or Random Forest training for receptive fingerspelling detection.

### 2. CSL-News (Continuous Sign Language)
- **Name**: CSL-News
- **Description**: Large-scale dataset used for RGB-Pose pre-training in continuous sign language recognition models.
- **Supported Sign Language**: CSL (Chinese Sign Language)
- **Size**: Large (Varies by split)
- **License**: Academic use
- **Download Link**: [HuggingFace - CSL News](https://huggingface.co/datasets/ZechengLi19/CSL-News)
- **Intended Usage**: Future integration for Continuous Sign Language Translation and multilingual scaling.

### 3. OpenASL & How2Sign
- **Name**: OpenASL / How2Sign
- **Description**: Continuous ASL translation datasets.
- **Supported Sign Language**: ASL
- **Size**: >80 hours of video content
- **License**: CC-BY-NC 4.0
- **Download Link**: [How2Sign Project](https://how2sign.github.io/)
- **Intended Usage**: Pose-only fine-tuning for semantic translation and robust gesture recognition.

## Integration Strategy
To use these datasets with our current architecture:
1. Run MediaPipe Landmark extraction over the raw dataset videos/images.
2. Save the extracted `x,y,z` coordinates as `.npy` arrays.
3. Map these paths to a `.csv` file.
4. Run `Pipelines/train_pipeline.py` with the generated CSV metadata to train the models.
