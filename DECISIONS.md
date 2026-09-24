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

## 2026-09-23: Training, evaluation, and analysis code

- **Training and evaluation are a Python package run from the command line; a notebook only makes figures.**
  Runs take minutes each and there are 24 of them, so they must run unattended and resume after an interruption.
  Code in `src/hw1` diffs cleanly in git and can be tested.
  `notebooks/analysis.ipynb` reads only `results/` and saves figures to `results/figures/`.
  A notebook driven workflow was rejected because long seed sweeps are awkward in it and its outputs bloat the repo.
  The notebook is committed with outputs cleared; the figures are committed as PNG files instead.
- **The command line follows DomainBed: `hw1 train`, `hw1 sweep`, `hw1 collect`, `hw1 probe`.**
  Every setting lives in one `TrainConfig` dataclass, and each field is also a flag, so defaults are typed and live in one place.
  YAML config files, as in the MixStyle release, were rejected because they add a dependency and a second place settings can hide.
  Each run saves its resolved `config.json`, so any result can be traced back to its settings.
- **One run folder per method, target, and seed, under `runs/`, with `metrics.json` written last.**
  Its presence marks a finished run, which is how `hw1 sweep` skips completed work and resumes.
  `runs/` holds checkpoints and stays out of git; `hw1 collect` copies everything the notebook needs into `results/`, which is committed.
- **Both methods use the MixStyle paper's PACS recipe.**
  SGD with lr 0.001, momentum 0.9, weight decay 5e-4, batch 64, 50 epochs, and a cosine schedule, from the official config and the Dassl defaults.
  Augmentation is Dassl's: random flip, and half the time a resize to 1.125 times 224 followed by a random 224 crop.
  This replaces the RandomResizedCrop in the first plan, so our ERM baseline matches the one MixStyle was published against.
  One recipe for both methods keeps the comparison fair; the DomainBed recipe (Adam, lr 5e-5, 5000 steps) was rejected for the same reason.
- **MixStyle is built first; DANN comes only after MixStyle results exist.**
  The deadline leaves room for one method done well.
  Methods follow DomainBed's `Algorithm` interface (`update(x, y, d)` and `predict(x)`), and every batch carries domain labels, so DANN fits later without touching the training loop.
- **MixStyle uses random mixing, is inserted after ResNet layers 1 to 3, and has p = 0.5 and alpha = 0.1.**
  These are the paper's PACS settings; the paper found mixing after layer 4 hurts because that layer is close to the labels.
  Random mixing needs no domain labels, unlike the crossdomain variant.
  The module is adapted from Dassl (MIT license kept in the file), with its random draws moved from Python's `random` to torch so the run seed controls them.
- **The training loader drops its last partial batch.**
  A final batch of one or two images gives MixStyle nothing to mix.
- **All four domains are held out in turn, with 3 seeds each.**
  24 runs at about 12 minutes each fit in one overnight sweep.
  Sketch stays the headline target.
- **Each epoch logs val, ID test, and OOD test accuracy, and the reported numbers come from the epoch with the best source val accuracy.**
  Logging OOD every epoch gives the learning curves for the report; it is never used to pick the epoch.
- **Seeds fix initialization, data order, and MixStyle draws, but `cudnn.benchmark` stays on.**
  Runs repeat statistically, not bit for bit, and the 3 seed spread measures that variation.
  Bitwise determinism was rejected because it slows every convolution for no gain in what the report can claim.
- **The domain probe compares source ID test features against an equal sized random sample of the held out domain.**
  Equal counts put chance at 50%, which the A distance formula $d_A = 2(1 - 2\epsilon)$ assumes.
  The probe is a standardized logistic regression scored with 5 fold cross validation.
- **Figures use a fixed color per method (ERM blue, MixStyle orange, DANN aqua), checked with a colorblind palette validator.**
  A method keeps its color in every figure, and every figure has a legend so color is never the only cue.

## 2026-09-23: Sweep order and a per layer domain probe

- **The sweep runs seed first, then held out domain, then method.**
  A sweep cut short still leaves complete ERM vs MixStyle pairs, and seed 0 covers all four held out domains within about an hour.
- **The domain probe now runs after every ResNet stage on per channel mean and std, and includes the ImageNet weights as a reference.**
  This replaces the single probe on the final features from the entry above.
  That probe was saturated: d_A was 1.98 for ERM and 1.99 for MixStyle on Sketch, so it could not tell the methods apart.
  Channel mean and std are the style statistics MixStyle mixes, so probing them layer by layer shows where each method keeps or removes domain information.
  The ImageNet reference separates what fine tuning on PACS did from what the pretrained network already encoded.
  On Sketch, the probe stays saturated at every layer, even for ImageNet, because grayscale line drawings are trivially identifiable from early channel statistics.
  A weaker probe (strong regularization or a few PCA components) was rejected because pulling d_A below 2 that way depends on an arbitrary setting.

## 2026-09-23: DANN dropped

- **DANN will not be implemented for this homework; MixStyle is the only generalization method.**
  The full ERM and MixStyle sweep takes about 3 hours, and the remaining time before the deadline goes to understanding the results and writing the report.
  The `Algorithm` interface still leaves room to add DANN later.

## 2026-09-24: Report figures and the LaTeX report

- **ID vs OOD accuracy is a dot plot, not bars.**
  The bar chart started its axis at 40%, which makes bar lengths misleading, and on held out Photo the OOD fill rose above the ID outline.
  Bars from 0% were rejected because the 4 to 8 point MixStyle gains become hard to see.
  In the dot plot each line's length is the gap, so the separate gap bar chart was deleted rather than fixed.
- **Held out Sketch gets confusion matrices, from a new `hw1 confusion` command.**
  The t-SNE by class hinted that Sketch errors cluster; counting predictions shows it precisely: ERM predicts "elephant" for 46% of Sketch people.
  `results/confusion.csv` stores counts per method, target, seed, split, true class, and predicted class, zeros included, so the notebook can draw any run without `runs/`.
  Per image predictions were rejected as far larger with no extra use for the report.
  Every recomputed accuracy matched `runs.csv`, confirming the checkpoints are the reported ones.
  The matrices use a gray scale, and the two share one scale so cells compare directly.
- **The t-SNE figure has a second row colored by class, and domains no longer use the method colors.**
  Art had been ERM blue and Cartoon MixStyle orange, which broke the rule that a method keeps its color everywhere.
- **The Sketch learning curves shade the min to max over seeds around each OOD line.**
  It shows that the MixStyle gain exceeds seed noise from about epoch 12 on.
- **The A distance figure stays in the notebook but leaves the report.**
  Its finding (MixStyle does not reduce domain separability) fits in a sentence, and 2 pages are tight.
- **Every figure is saved as PDF next to the PNG.**
  LaTeX gets vector figures; the PNGs stay for the README and quick viewing.
- **The report is LaTeX in `report/`, built by a Makefile with `pdflatex` and `bibtex`.**
  LaTeX gives the tightest control over fitting 2 pages; Markdown through pandoc and writing outside the repo were rejected.
  The Makefile spells out the passes because `latexmk` is not installed.
- **The results table is written by the notebook as a complete tabular, `report/table_id_ood.tex`.**
  Numbers are never copied by hand, so a rerun cannot leave the report stale.
  The file holds the whole tabular because `\input` of bare rows followed by `\bottomrule` fails inside a tabular.
  An OOD mean is bolded only when it beats the other method by more than either method's seed std, so held out Photo has no bold.

## 2026-09-24: Two column report

- **The report is two columns, and the 2 page limit is taken to exclude the references.**
  Two columns fit more text around the figures than one column at the same font size.
  The table and the confusion matrices span both columns; the dot plot and the learning curves each fit one column.
- **Report figures are drawn at their printed width with 8 pt text.**
  The notebook's `TEXT_WIDTH` and `COLUMN_WIDTH` match the margins and column gap in `report/main.tex`.
  Shrinking the old 7 inch figures into a column would have cut their text to about 5 pt.
  The Sketch curves lost their end of line labels for a legend entry that says solid is OOD, since the labels did not fit a column.
- **The t-SNE figure leaves the report.**
  It was an appendix figure, and the confusion matrices make its point with numbers.
  It stays in the notebook.
- **The built report PDF is not committed.**
  The submitted PDF links to the repo, and the PDF is rebuilt from committed sources with `make`.
