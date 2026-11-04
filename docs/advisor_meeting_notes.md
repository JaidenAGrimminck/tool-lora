# Advisor meeting notes — Jamal Hashim

Notes from the team's meeting with our advisor, Jamal Hashim, about project scope,
evaluation, and training. Two team members' notes are merged below; nothing has been
added beyond what was said. Meeting date not recorded.

## Overarching goal

- Reduce the amount of context taken up by tools.
- Bake the tool catalog into the weights so the model knows which tools it has
  available.
- A hypernetwork takes in the tools and produces weights (a LoRA adapter) for the
  base model.

## What to investigate

- How hyperparameters and design decisions in the hypernetwork affect **training time
  and accuracy**.
- The hypernetwork is meta-trained once; after that, a single forward pass produces
  the weights. Investigate this meta-training and how it affects the hypernetwork's
  accuracy on tool selection.
- How much time it actually saves when choosing and using tools.

## Evaluation

- The task is **tool selection only**. Given a query and a set of tools (e.g. 8 or 16),
  compile the tools with the hypernetwork, produce a LoRA, and output the tool that is
  relevant to the query.
- Grading is on selecting the right tool, not on calling it. We do not need to run the
  tool. Having the model actually use tools turns out to be really hard.
- Jamal will send the evaluation datasets.
- Benchmark normal models first; those numbers can go in the midpoint presentation.

## Training

- **Training is the biggest time sink** and much more of a bottleneck than evaluation.
  Training can take a long time.
- We don't have to train a lot; the models are big. Abbreviated training runs or
  training with less data are fine.
- Benchmark how long training takes; it should be reasonable.
- Don't train on calling the tool — **train on selecting the tool**.
- Jamal will not send training sets; he will tell us about them. We don't have to use
  those and may use a different dataset.
- Train on **similarly formatted tools**, but make sure we are **not training on the
  evaluation tools themselves**.

## Models

- Focus on the **Doc-to-LoRA (D2L)** hypernetwork.
- Read SHINE, but it is not needed for now; only if time is left over.

## Compute

- Benchmark only on Perlmutter.
- We will probably need the **80 GB nodes**. Interactive 80 GB nodes still provision
  very fast, so use them as well.

## Timeline and deliverables

- Midpoint presentation on **Nov 9**.
- Plan out the entire project. We don't have to stick to the proposal document; changing
  the plan is fine as long as it stays reasonable and things come up.
- Once the project sheet is complete, extra investigation is welcome if there is time.
