# ADR 0004: Universal Sign Representation (USR)

**Date:** June 2026

## Problem
As the platform vision expanded from American Sign Language (ASL) to Indian Sign Language (ISL) and beyond, we faced an architectural scaling issue. If we wanted to support translation between 3 sign languages and 2 spoken languages, we would theoretically need to build `3 x 2 = 6` different models.

## Options Considered
1.  **Direct Mapping Models:** Train a massive, separate neural network for every single language pair (e.g., ASL-to-English, ISL-to-English, ASL-to-ISL).
2.  **Universal Sign Representation (USR):** Train a single, shared Encoder that extracts the physical concept of the motion (the USR), and use lightweight Decoders/Heads for specific languages.

## Pros & Cons

### Option 1: Direct Mapping Models
*   *Pros:* Easier to train isolated models. Well-documented in older literature.
*   *Cons:* `O(N^2)` scaling problem. Every time we add a new language, the amount of models we have to train and host on our servers grows exponentially. 

### Option 2: Universal Sign Representation
*   *Pros:* Linear scaling `O(N)`. The core "physics engine" (the Spatial Encoder + Temporal Transformer) is trained once. To add a new language like French Sign Language (LSF), we only need to train a tiny linear classification head on top of the USR. Cross-translation (ASL to ISL) happens for free.
*   *Cons:* Highly experimental. Requires forcing the neural network to learn an abstract, intermediate mathematical space rather than just memorizing direct word mappings.

## Final Choice
We selected **Option 2: Universal Sign Representation (USR)**.

This is the defining architectural bet of the Version 1.0 platform. By forcing the Transformer to bottleneck into a USR embedding, we transform Uni-Sign from a simple translator app into a highly scalable, global language platform. 

## Future Reconsideration
If empirical benchmarking shows that the USR bottleneck destroys the linguistic nuance of specific regional dialects, we may need to fall back to Direct Mapping for specific, highly-nuanced language pairs.
