# Documentation

This repository should be read as a small SSM and Mamba learning lab.

The current downstream example is subject-predicate-object extraction, but that
is only one task used to exercise the architecture. The main purpose of the repo
is to make it easy to read, modify, and experiment with Mamba-2-style and
Mamba-3-style state space models.

The package and CLI names still contain `spo` because the first end-to-end demo
task in the repo was SPO extraction.

## Suggested Reading Order

1. [Chapter 1: SSM Foundations](./01-ssm-foundations.md)
2. [Chapter 2: Mamba](./02-mamba.md)
3. [Chapter 3: Mamba-2](./03-mamba-2.md)
4. [Chapter 4: Mamba-3](./04-mamba-3.md)
5. [Chapter 5: Repository Overview](./05-repository-overview.md)
6. [Chapter 6: Project Workflows](./06-project-workflows.md)

## Chapters

- `01-ssm-foundations.md`
  Core SSM concepts and the vocabulary needed to read the code.
- `02-mamba.md`
  The conceptual bridge from general SSMs to Mamba-style selective state
  spaces.
- `03-mamba-2.md`
  The focused architecture chapter for `Mamba2Block`.
- `04-mamba-3.md`
  The focused architecture chapter for `Mamba3Block`.
- `05-repository-overview.md`
  How the codebase is organized as an experimentation sandbox.
- `06-project-workflows.md`
  How to use the repo for pretraining, fine-tuning, and architecture
  comparison.

If you are here to modify the architecture, read Chapters 1 through 4 first. If
you are here to run experiments, jump to Chapters 5 and 6 after the
foundations pass.
