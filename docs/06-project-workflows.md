# Chapter 6: Project Workflows

This document explains how to use the repository as an experimentation platform
for SSM and Mamba architectures.

The current workflows are:

- raw language-model pretraining
- fine-tuning on a toy SPO extraction task

The second workflow is only one example of how the base architecture can be
used. The architecture itself is the main subject of the repository.

## Workflow 1: Pretrain The Architecture As A Language Model

The pretraining entry point is `ssmlab/mamba/pretrain.py`.

Use this workflow if you want to answer questions like:

- can this block learn ordinary next-token prediction?
- how does `mamba2` compare with `mamba3`?
- how does tokenizer choice affect learning?
- what happens when I change `state_dim`, `head_dim`, or `mimo_rank`?

## Data Sources

Pretraining supports:

- TinyStories through the Hugging Face `datasets` package
- a local text file

TinyStories is the default because it is small enough for educational
experiments but still gives real language-model behavior.

The default `mamba3` shape in the training CLIs is now roughly 1M parameters,
which is still small enough for inexpensive single-GPU runs.

## Tokenizer Choice During Pretraining

The pretraining path is built around the byte tokenizer.

Why the byte tokenizer is the better fit for raw LM pretraining:

- it preserves raw text exactly
- it avoids lowercase normalization
- it handles arbitrary punctuation and Unicode bytes consistently

The character tokenizer is still present in the repo, but it is mainly useful
for tightly formatted downstream tasks like the SPO demo.

## Example: TinyStories Pretraining

```bash
uv run ssmlab-mamba-pretrain \
  --architecture mamba3 \
  --tokenizer byte \
  --mimo-rank 2 \
  --max-train-stories 20000 \
  --max-val-stories 2000 \
  --seq-len 256 \
  --batch-size 16 \
  --output-dir runs/tinystories_mamba3
```

This workflow:

1. loads raw text
2. tokenizes it
3. concatenates documents with EOS separators
4. slices the token stream into fixed-length windows
5. trains standard next-token prediction

## Evaluation During Pretraining

The pretraining script reports:

- training loss
- validation loss
- validation perplexity
- short sample generations

This is the right workflow when your goal is to study the architecture itself as
a language model rather than a task-specific extractor.

## Workflow 2: Fine-Tune On The SPO Demo Task

The fine-tuning entry point is `ssmlab/mamba/train.py`.

This path is useful because it shows how the same base architecture can be
adapted to a structured prompt-response task.

The current prompt format is:

```text
extract: <sentence> answer:
```

and the model is trained to generate a bracketed triple list.

This is not the repository's main purpose. It is the current example downstream
adapter.

## Example: Fine-Tune From Scratch

```bash
uv run ssmlab-mamba-train \
  --architecture mamba3 \
  --tokenizer char \
  --mimo-rank 2 \
  --output-dir runs/spo_mamba3
```

This is a lightweight way to test whether architectural changes still behave
reasonably on a simple structured generation task.

## Example: Fine-Tune From A Pretrained Checkpoint

```bash
uv run ssmlab-mamba-train \
  --architecture mamba3 \
  --tokenizer byte \
  --mimo-rank 2 \
  --d-model 160 \
  --n-layers 5 \
  --head-dim 16 \
  --state-dim 16 \
  --init-checkpoint runs/tinystories_mamba3/best.pt \
  --output-dir runs/spo_mamba3_ft
```

This workflow lets you study how the architecture behaves after a basic language
model pretraining stage and then a task-specific fine-tuning stage.

## Checkpoint Compatibility Rules

If you use `--init-checkpoint`, the repo loads the checkpoint strictly.

That means:

- the tokenizer state must match exactly
- the model shapes must match exactly
- the architecture choice must match

Practical implications:

- a byte-tokenized checkpoint cannot initialize a char-tokenized model
- changing `d_model`, `n_layers`, `head_dim`, `state_dim`, or `mimo_rank`
  breaks compatibility
- `mamba2` checkpoints should be used with `mimo_rank = 1`

This strict behavior is good for architecture experiments because it prevents
silent partial loads.

## Why The SPO Task Is Still Useful

Even though SPO extraction is not the main point of the repository, it is a good
testbed because it stresses several useful properties:

- copying prompt information into a formatted answer
- retaining multiple facts across a short sequence
- producing structured output
- learning a prompt-conditioned generation task

So it acts as a fast downstream sanity check after architectural changes.

## Current Evaluation Signals

## Pretraining

Use these signals when studying the architecture as a general LM:

- validation loss
- perplexity
- sample generations

## Fine-Tuning

Use these signals when studying downstream adaptation:

- validation loss
- exact-match triple accuracy
- qualitative prediction samples

These metrics answer different questions. Loss tells you about token prediction,
while exact match tells you whether the full structured output is correct.

## How To Use The Repo For Architecture Experiments

If your real goal is "learn and experiment with SSMs", these are good experiment
patterns.

## 1. Compare `mamba2` And `mamba3`

Hold most hyperparameters fixed and swap:

- `--architecture mamba2 --mimo-rank 1`
- `--architecture mamba3 --mimo-rank 2`

Observe differences in:

- convergence speed
- stability
- pretraining sample quality
- fine-tuning exact match

## 2. Vary `state_dim`

This changes how much recurrent memory each head has.

Questions to ask:

- does a larger recurrent state help pretraining?
- does it help multi-clause SPO extraction?
- does it make optimization harder?

## 3. Vary `head_dim`

This changes the internal channel width per head.

It affects the shape of the recurrent memory matrix and how hidden channels are
partitioned.

## 4. Vary `mimo_rank` In `mamba3`

This specifically tests the added expressiveness of the rank-expanded path.

Questions to ask:

- does a larger rank help enough to justify the extra parameters?
- does it improve pretraining first, downstream fine-tuning second, or neither?

## 5. Pretrain Then Fine-Tune

This is the most useful end-to-end workflow in the repo today.

It answers:

- does the architecture learn general language patterns first?
- does that help a structured downstream task later?
- do different architecture choices transfer differently?

## How To Add Your Own Downstream Task

To use this repo for a different task, keep the architecture and replace the
task-specific edges.

Typical steps:

1. define a prompt-target text format
2. create a dataset builder like `ssmlab/common/data.py`
3. decide whether you need prompt masking
4. reuse `TinyMambaLM`
5. write a small inference script for the new task

This is the intended extension point of the repository.

## Recommended Workflow For New Readers

If you are using the repo as learning material:

1. run a very small `ssmlab-mamba-pretrain` experiment
2. inspect sample generations
3. run a small `ssmlab-mamba-train` experiment
4. compare `mamba2` and `mamba3`
5. then start editing `ssmlab/mamba/model.py`

That sequence gives you both architectural context and a feedback loop for your
changes.
