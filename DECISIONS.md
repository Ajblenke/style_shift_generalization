# Decisions

A log of the design decisions in this project and why each was made.
New entries go at the bottom under a dated heading.
Existing entries are never rewritten; a reversed decision gets a new entry that says so.

## 2026-09-22: Planning (recorded from the README plan)

- **Dataset: PACS.**
  Its four domains differ mainly in style, which is the shift the methods in this project target.
  It has 7 classes and about 10k images, so a ResNet-18 run takes minutes on an 8 GB GPU.
  It is on the professor's list of datasets.
  Office-Home was rejected because its 65 classes make training slower and its domain gaps are smaller and noisier.
  CIFAR-10-C was rejected because its shift is synthetic corruption, not domain, which fits MixStyle and DANN poorly.
- **Protocol: leave one domain out, with Sketch as the main target.**
  Holding out a whole domain tests generalization to data the model never saw.
  Sketch is the furthest domain from the other three, so it shows the largest shift.
- **Model: ResNet-18 pretrained on ImageNet.**
  It is in the professor's spec, fits in 8 GB, and trains fast enough to run several seeds.
- **Generalization method: MixStyle leads, DANN is the alternative.**
  MixStyle is about 15 lines, needs no extra loss or domain labels, trains stably, and was named in the spec.
  DANN ties to the domain adaptation bound from lecture but needs a minimax loop that is sensitive to its settings.
- **Model selection uses only source domain validation data.**
  Tuning on the held out domain leaks the test set into training choices (Gulrajani and Lopez-Paz, 2021).
- **Every configuration runs with 3 seeds.**
  One run cannot separate a real difference from seed noise.
- **Environment: uv, Python 3.13, PyTorch from the CUDA 13.0 wheel index.**
  The RTX 5060 is a Blackwell card and needs a CUDA 12.8 or newer build.
  uv's lockfile makes the environment reproducible.

## 2026-09-22: Repository and data

- **The root commit went straight to main, and all later work goes through feature branches and PRs.**
  An empty repo has no main to branch from.
  The branch guard hook blocks commits on main from Claude, so Joseph made the root commit himself.
- **The GitHub repo is private now and becomes public before submission.**
  This leaves time to confirm that no data, checkpoints, or course slides were committed.
- **PACS comes from the Hugging Face dataset `flwrlabs/pacs`.**
  It is one cached parquet file with a domain column, and its counts match the paper exactly.
  The DomainBed Google Drive zip was rejected because Drive often rate limits or blocks automated downloads.
  The original authors' split files were rejected because we define our own split below.
- **The dataset is pinned to revision `394113073258ead631f617d2e13bb377c0715c4b`.**
  An upstream edit to the dataset then cannot silently change our data.
- **The parquet file is exported to `data/pacs/<domain>/<class>/<file>` with the original bytes.**
  This matches the original PACS layout and works with torchvision's `ImageFolder`.
  Writing the bytes unchanged avoids any loss from reencoding (sketch is PNG, the rest are JPEG).
- **The download script checks the per domain counts against the paper.**
  A partial or altered download fails loudly instead of quietly changing results.
- **Each domain is split 70/10/20 into train, val, and test.**
  Val is used for model selection and test is the ID test, so the reported ID accuracy is never used to pick a model.
  The DomainBed style 80/20 split, where one split does both jobs, was rejected because it makes ID accuracy slightly optimistic.
  The cost is that our numbers are not directly comparable to DomainBed tables.
- **The split is stratified by domain and class, with seed 0, after sorting paths.**
  Splitting each group separately keeps rare classes, such as the 80 sketch houses, present in every split.
  Sorting first makes the split independent of filesystem order, and it was verified to be identical across runs.
- **All four domains are split, not only the three sources.**
  Any domain can then be held out without generating a new split.
- **The split is saved in `splits/pacs.csv` and committed.**
  Every run and every seed uses the exact same images, and anyone who clones the repo can reproduce them.
  The script refuses to overwrite it without `--force`, because a changed split would make earlier results incomparable.
- **Code comments explain why, not what.**
  Comments that restate the code go stale and add noise for readers of a public repo.
  The rule is recorded in `CLAUDE.md` so it holds for all future code.
- **Decisions are recorded in this file, append only.**
  The report must justify the design, and a dated log keeps the reasoning from being lost or rewritten after the fact.
