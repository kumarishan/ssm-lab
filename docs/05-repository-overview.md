# Chapter 5: Repository Overview

This repository is best understood as a small experimentation sandbox for state
space language models.

The current example tasks are:

- raw language-model pretraining on TinyStories or a local text file
- fine-tuning on a toy subject-predicate-object extraction task

Those tasks are useful because they exercise the architecture in two different
ways:

- pretraining tests whether the SSM can model ordinary token sequences
- SPO fine-tuning tests whether the same model can be adapted to a structured
  downstream generation task

The repo is not fundamentally "about SPO extraction". SPO is just the example
application currently implemented end to end.

## Mental Model Of The Repo

You can think of the repository as having four layers:

1. architecture
2. tokenization
3. training workflows
4. downstream task adapters

The architecture is the main subject. The rest exists to make experiments with
that architecture easy to run.

## Architecture Layer

The core architecture lives in `ssmlab/mamba/model.py`.

Main objects:

- `MambaConfig`
  Holds the architecture hyperparameters.
- `Mamba2Block`
  The simpler Mamba-2-style selective SSM block.
- `Mamba3Block`
  The more advanced educational Mamba-3-style block.
- `TinyMambaLM`
  A tiny causal language model that stacks one of the block types.

This is the file you modify if your goal is:

- to change the recurrence
- to add a new block variant
- to compare architectural choices
- to test how hyperparameters affect behavior

## Tokenization Layer

Tokenizers live in `ssmlab/common/tokenizer.py`.

There are two tokenization modes:

- `CharTokenizer`
  Small and easy to inspect. Good for tightly formatted tasks like the SPO demo.
- `ByteTokenizer`
  Preserves raw text exactly. Better for open-ended language modeling such as
  TinyStories pretraining.

This split matters because the tokenizer changes both the vocabulary size and
the learning problem. If you initialize from a checkpoint, the tokenizer must
match exactly.

## Training Workflow Layer

There are two top-level training scripts.

## `ssmlab/mamba/pretrain.py`

This is the raw next-token language-model training path.

It:

- builds a tokenizer
- loads TinyStories or local text
- packs text into fixed-length autoregressive windows
- trains the language model with standard next-token loss
- reports validation loss and perplexity
- prints short sample generations

This path is the most direct way to study the architecture as a language model.

## `ssmlab/mamba/train.py`

This is the current fine-tuning path for the downstream SPO task.

It:

- builds synthetic prompt-target examples
- masks the prompt portion in the loss
- fine-tunes the same `TinyMambaLM`
- reports both token loss and exact-match extraction accuracy

This script is useful because it shows how to adapt the base architecture to a
structured generation task without changing the model definition.

## Data Adapters

The repo has two data preparation paths:

## `ssmlab/common/pretrain_data.py`

This file prepares raw text for language-model pretraining.

Key responsibilities:

- load TinyStories or local text
- concatenate documents with EOS markers
- slice the long token stream into fixed-length windows

## `ssmlab/common/data.py`

This file prepares the toy SPO task.

Key responsibilities:

- generate synthetic sentences
- build prompts and expected targets
- parse model output back into triples

If you want to add a new downstream task, this file is the easiest pattern to
copy.

## Inference Layer

`ssmlab/mamba/infer.py` loads a checkpoint and runs the SPO prompt format in
interactive or one-shot mode.

This script is task-specific. It is not the only way the architecture could be
used. It is just the current inference path for the repo's demo fine-tuning
task.

## How The Pieces Fit Together

## Pretraining Path

```text
raw text
-> tokenizer
-> packed token windows
-> TinyMambaLM
-> next-token loss
-> checkpoint
```

## Fine-Tuning Path

```text
synthetic SPO examples
-> prompt + target text
-> tokenizer
-> TinyMambaLM
-> masked next-token loss
-> checkpoint
-> task-specific inference
```

In both cases, the central object is still the same causal language model. What
changes is the data and the loss masking.

## What To Change For Architecture Experiments

If your goal is to learn and experiment with SSMs, the most useful knobs are:

- `architecture`
  Switch between `mamba2` and `mamba3`.
- `d_model`
  Overall channel width.
- `n_layers`
  Depth of the language model.
- `head_dim`
  Per-head channel width inside the SSM block.
- `state_dim`
  Size of the recurrent state.
- `conv_kernel`
  Width of the local convolution in the Mamba-2 path.
- `mimo_rank`
  Rank expansion used by the Mamba-3 path.
- `bc_norm_eps`
  Numerical stability term for B/C normalization.

These knobs matter more for the learning goal of the repo than the current
choice of downstream dataset.

## How To Add A New Downstream Task

If you want to use the repository for something other than SPO extraction, the
high-level steps are:

1. define a prompt-target format
2. create a dataset builder similar to `ssmlab/common/data.py`
3. build a task-specific collate and loss mask if needed
4. reuse `TinyMambaLM`
5. write a small inference script for the new task

In other words, the repo is already structured so the architecture is reusable
and the task logic stays mostly at the edges.

## Suggested Study Path In Code

If you want to learn from the code directly, use this order:

1. `ssmlab/mamba/model.py`
2. `ssmlab/common/tokenizer.py`
3. `ssmlab/common/pretrain_data.py`
4. `ssmlab/mamba/pretrain.py`
5. `ssmlab/common/data.py`
6. `ssmlab/mamba/train.py`
7. `ssmlab/mamba/infer.py`

That order keeps the architecture first and the example task second.
