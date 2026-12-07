# Word embeddings for morphologically complex languages

An extension of Stanford's [GloVe](https://nlp.stanford.edu/projects/glove/) that learns separate vectors for a word's **base form** (lemma) and its **grammatical form** (tagset). Every inflected form of a Polish word (*jabłko*, *jabłka*, *jabłek*, *jabłkami*, ...) then shares one base-form vector, so even rare forms benefit from the occurrences of all the others.

> **Note:** Written by hand (without AI) in May–June 2016 as a BSc thesis project at the Institute of Computer Science, University of Wrocław.
> In December 2026 it was tidied up for presentation with the help of AI. Only the documentation and tooling changed; the code is as it was.
> See [Project history](#project-history).

![Month names in different grammatical cases, placed by their base-form vectors only](latex/thesis/vectors_bf_miesiace.png)

*t-SNE projection of month names in mixed grammatical cases (e.g. *stycznia* = "of January", *grudniu* = "in December"), placed by their base-form vectors only. Figure from the thesis.*

## About

This is the code and text of my BSc (licencjat) thesis, *Word embeddings for morphologically complex languages* (Polish title: *Zanurzenia słów dla języków o bogatej morfologii*). It was supervised by dr Jan Chorowski at the Institute of Computer Science, University of Wrocław, and defended on 30 June 2016. The work was later presented at the Theoretical Foundations of Machine Learning (TFML) 2017 conference at the Jagiellonian University, and published as:

> G. Jurdziński, *Word Embeddings for Morphologically Complex Languages*, Schedae Informaticae, vol. 25 (2016), pp. 127–138.
> [doi:10.4467/20838476SI.16.010.6191](https://doi.org/10.4467/20838476SI.16.010.6191) · [article page](https://ejournals.eu/en/journal/schedae-informaticae/article/word-embeddings-for-morphologically-complex-languages)

**The problem.** Models like word2vec and GloVe treat every inflected form as an unrelated word. In a language like Polish, a noun has up to 14 forms and a verb many more, so each form is seen less often, and these models score noticeably worse on the syntactic part of the word-analogy test.

**The idea.** A morphosyntactic dictionary ([PoliMorfologik](https://github.com/morfologik/polimorfologik)) splits each word into a base form and a tagset, e.g. *jabłek* → *jabłko* + `subst:pl:gen:n2`. In the GloVe cost function, each word vector is replaced by the sum of its base-form and tagset vectors (and likewise for context vectors and biases):

$$J^{(2)} = \sum_{i,j} f(X_{ij}) \left( (w_i + v_i)^\top (\tilde{w}_j + \tilde{v}_j) + b_i^w + b_i^v + \tilde{b}_j^w + \tilde{b}_j^v - \log X_{ij} \right)^2$$

The modified trainer (`GloVe/src/glove.c`, changes marked `// <GJu>`) learns these vectors with AdaGrad in the same pass that trains the regular GloVe vectors, so one run produces both models. Words missing from the dictionary become their own base form and share one empty tagset, so their embeddings are not tied to any other word.

**Evaluation.** I translated Mikolov's word-analogy test into Polish and added a nominative → genitive category, giving 18,869 questions in 14 categories. I also introduced a test based on the Polish WordNet, Słowosieć: the average graph distance between a word and its nearest neighbours in vector space. Models were trained on a February 2016 Polish Wikipedia dump (vocabulary of words with ≥ 20 occurrences, window size 10). Word-analogy accuracy for 300-dimensional vectors, from the thesis (logs in [`GloVe/eval/results_300.txt`](GloVe/eval/results_300.txt)):

| Vectors (300-dim)                        | Semantic | Syntactic | Total     |
|------------------------------------------|---------:|----------:|----------:|
| GloVe (baseline)                         | **57.64%** | 28.64%  | 43.54%    |
| base form + tagset                       | 20.15%   | 43.46%    | 31.49%    |
| base form + tagset + GloVe word          | 40.97%   | 48.01%    | 44.39%    |
| 0.3 · base form + 0.3 · tagset + 0.4 · word | 51.87% | 50.53%    | **51.22%** |
| 0.4 · base form + 0.4 · tagset + 0.2 · word | 30.60% | **61.57%** | 45.66%   |

Splitting words improves syntactic accuracy considerably at some cost to semantics, and a weighted sum balances the two best. In the WordNet test, the nearest neighbours of base-form vectors were much closer in Słowosieć than those of GloVe vectors: an average distance of 0.49–0.60 against 2.09–2.27, where lower is better. See [`latex/thesis/grzegorz_jurdzinski_lic.pdf`](latex/thesis/grzegorz_jurdzinski_lic.pdf) for the details, and [Known issues](#known-issues-and-limitations) for a bug that affects two of the rows above.

## Features

- **Extended GloVe trainer** (C, POSIX threads). It writes five vector sets per run: regular GloVe, base forms, tagsets, base form + tagset per word, and all three summed.
- **Dictionary preprocessing:** lowercases and sorts PoliMorfologik, and maps every vocabulary word to its base form and tagset (`scripts/get_forms.py`).
- **Weighted combinations** of base-form, tagset and GloVe vectors (`scripts/sum_vectors.py`).
- **Polish word-analogy test set:** 8,869 semantic and 10,000 syntactic questions (`GloVe/eval/question-data/`).
- **WordNet-based evaluation** (`scripts/evaluate_wordnet.py`) and t-SNE exploration (`scripts/explore_vectors.ipynb`).
- **LaTeX sources and PDFs** of the thesis and the defence slides.

## Tech stack

- **C** with POSIX threads and GNU Make, on top of GloVe v0.2 (Stanford NLP, Apache-2.0)
- **Python 2.7** with numpy; scikit-learn, NLTK and [bhtsne](https://github.com/lvdmaaten/bhtsne) for the WordNet test and the notebook
- **Bash** for the pipeline scripts
- **LaTeX:** the University of Wrocław `iithesis` class for the thesis, Beamer for the slides
- **Data:** PoliMorfologik 2.1 (February 2016), Polish Wikipedia dump of 3 February 2016, Słowosieć
- **Added in 2026:** Docker (`python:2.7.18-buster`: Python 2.7.18, gcc 8.3, numpy 1.16.6) and a root Makefile

Code, identifiers and the thesis are in English. Some comments, working notes and file names are in Polish (e.g. the header of `glove.c`, and `mianownik-dopelniacz-pl.txt`, the nominative-genitive analogies), and the defence slides are in Polish.

## Project structure

```
GloVe/                      fork of Stanford GloVe (Apache-2.0, see GloVe/LICENSE)
  src/glove.c               the extended model; changes marked // <GJu> ... // </GJu>
  src/vocab_count.c, cooccur.c, shuffle.c    upstream tools, unchanged
  Makefile                  upstream build
  demo50.sh                 full pipeline: vocabulary, base forms/tagsets, co-occurrences, 50-dim training
  demo100.sh … demo300.sh   larger vectors; reuse the vocabulary and co-occurrences from demo50.sh
  run_tests_*.sh            word-analogy evaluation of all vector variants
  eval/question-data/       word-analogy test translated to Polish
  eval/python/              evaluate.py (analogy test), distance.py, word_analogy.py (interactive)
  eval/results_*.txt        analogy results of the 2016 runs
  my_corpus/create_corpus.sh  cuts a sample from the Wikipedia dump
scripts/
  lowercase.py              lowercases the dictionary
  get_forms.py              vocabulary -> base_forms.txt, tagsets.txt, connect.txt
  sum_vectors.py            weighted sums of base-form, tagset and GloVe vectors
  evaluate_wordnet.py       WordNet (Słowosieć) test; wordnet_results.txt is its 2016 output
  explore_vectors.ipynb     t-SNE plots of the vectors
latex/thesis/               thesis source and PDF
latex/prezentacja/          defence slides source and PDF
Makefile, Dockerfile, tools/demo.sh    added in 2026: build, Docker toolchain and demo
```

## Getting started

### Prerequisites

- **`make` and a C compiler** with pthreads, for the native build. Tested with Apple clang 21 on macOS (arm64), and with gcc 8.3 on Debian 10 inside the Docker image.
- **Docker**, for everything that uses Python: the scripts are **Python 2.7 only**, and the image provides it. Tested with Docker 28.5.
- **`curl` and network access:** `make dictionary` downloads PoliMorfologik 2.1 (a 30.5 MB zip that takes about 330 MB once prepared), and `make demo` downloads a sample text from [Wolne Lektury](https://wolnelektury.pl).

### Setup and running

```bash
make            # list the targets
make build      # compile vocab_count, cooccur, shuffle and the modified glove into GloVe/build/
make demo       # build the Docker image, prepare the dictionary, train a small model -> build/demo/
make clean      # remove GloVe/build/ and build/
```

`make demo` downloads *Pan Tadeusz* (a public-domain Polish epic poem of about 68,000 words), lowercases it and strips punctuation. It then runs the original `GloVe/demo50.sh` on that text in a throwaway copy of the repository inside the container, and copies the results to `build/demo/`. To use another plain-text file reachable by URL, run `make demo SAMPLE_URL=<url>`. The corpus is far too small for useful embeddings; the demo only shows the pipeline working.

The same steps without `make`, run from the repository root:

```bash
mkdir -p GloVe/build && gcc GloVe/src/glove.c -o GloVe/build/glove -lm -pthread -Ofast -march=native -funroll-loops -Wno-unused-result   # same for vocab_count, cooccur, shuffle
docker build -t bsc-glove-py27 - < Dockerfile
mkdir -p polimorfologik && curl -fL -o polimorfologik/polimorfologik-2.1.zip https://github.com/morfologik/polimorfologik/releases/download/2.1/polimorfologik-2.1.zip
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/src:ro -v "$PWD/polimorfologik":/dict -w /dict bsc-glove-py27 bash -c 'python -m zipfile -e polimorfologik-2.1.zip . && python /src/scripts/lowercase.py polimorfologik-2.1.txt lowercase.tmp && LC_ALL=C sort -t";" -k2,2 -o polimorfologik-2.1-lowercase.txt lowercase.tmp'
mkdir -p build/demo && docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/src:ro -v "$PWD/build/demo":/out bsc-glove-py27 bash /src/tools/demo.sh
```

`make dictionary` and `make image` run individual steps. `make shell` opens a shell in the image with the repository mounted read-write at `/work`. The prepared dictionary stays in `polimorfologik/`, which is gitignored; delete that folder to remove it, and `docker rmi bsc-glove-py27` removes the image.

## Usage

### Demo output

Output of `make demo` (shortened):

```
== Running GloVe/demo50.sh (build, vocabulary, base forms and tagsets, co-occurrences, training)
Using vocabulary of size 341.
base_forms_size = 249
tagsets_size = 173
12/07/26 - 11:52.28AM, iter: 001, cost: 0.031006, cost2: 0.024518
...
12/07/26 - 11:52.28AM, iter: 050, cost: 0.008823, cost2: 0.005534

== Word forms that share one base-form vector (most forms first)
  być          <- jest, był, było, będzie, są, była, byłem, były, jestem, jesteś
  ten          <- to, ten, tym, tej, te, tego, tych, tę
  on           <- on, ich, jego, ją, nich, niej, ona
  który        <- który, które, której, która, których, którą, którym
  swój         <- swe, swą, swej, swych, swym
  ręka         <- ręce, ręką, rękę, ręku, rąk
  pan          <- pan, panie, pana, panów, panu
  oko          <- oczy, okiem, oczyma, oczu
```

`cost` is the regular GloVe objective and `cost2` is the base form + tagset objective; both are trained in the same pass. The files in `build/demo/`:

| File                  | Contents |
|-----------------------|----------|
| `vocab.txt`           | vocabulary with counts (from `vocab_count`) |
| `base_forms.txt`, `tagsets.txt` | distinct base forms and tagsets, one per line |
| `connect.txt`         | line *i*: base-form line and tagset line of vocabulary word *i* |
| `not_found.txt`       | words missing from the dictionary |
| `vectors.txt`         | regular GloVe vectors (word + context) |
| `vectors_bf.txt`, `vectors_ts.txt` | base-form and tagset vectors |
| `vectors_words.txt`   | base form + tagset vector for every word |
| `vectors_sumall.txt`  | base form + tagset + regular GloVe vector for every word |

### Training on your own corpus

The input is a single text file with whitespace-separated tokens; lowercase it and remove punctuation first. Only the repository is mounted into the container, so put the file inside it, e.g. as `GloVe/corpus_and_stuff/raw.txt` (`corpus_and_stuff/` is gitignored). Then run:

```bash
make dictionary
make shell
# inside the container:
cd GloVe && mkdir -p corpus_and_stuff vectors_50
python ../scripts/lowercase.py corpus_and_stuff/raw.txt /tmp/lower.txt && tr -d '[:punct:]\r' < /tmp/lower.txt > corpus_and_stuff/text8
./demo50.sh
python ../scripts/sum_vectors.py corpus_and_stuff/connect.txt vectors_50/vectors.txt vectors_50/vectors_bf.txt vectors_50/vectors_ts.txt vectors_50/vectors_weighted.txt 0.3 0.3 0.4
python eval/python/evaluate.py --vocab_file corpus_and_stuff/vocab.txt --vectors_file vectors_50/vectors_weighted.txt
```

`evaluate.py` needs at least one question with all four words in the vocabulary in each of the 14 categories, so it crashes on very small corpora such as the demo text (see [Known issues](#known-issues-and-limitations)). The hyperparameters are variables at the top of `demo50.sh`: minimum word count 20, 50 dimensions, 50 iterations, window size 10, 12 threads and 4 GB of memory. Run `demo100.sh`, `demo200.sh` or `demo300.sh` after `demo50.sh` to train larger vectors from the same co-occurrences. `GloVe/build/glove` takes the upstream GloVe options plus `-base-forms-file`, `-tagsets-file` and `-connect-file` (defaults `base_forms.txt`, `tagsets.txt`, `connect.txt`), `-save-bf-file` and `-save-ts-file` (defaults `<save-file>_bf` and `<save-file>_ts`) and `-debug <level>`. The thesis models were trained on the full Wikipedia dump using the resources of the Wrocław Centre for Networking and Supercomputing (WCSS).

PoliMorfologik must be lowercased, since the corpus is lowercase, and sorted byte-wise by its second column (`LC_ALL=C sort -t";" -k2,2`); `make dictionary` does both. On a small test corpus in 2016, lowercasing the dictionary cut the words without a dictionary entry from 4,514 (15.62%) to 2,177 (7.33%). Large corpora can produce vocabulary lines with invalid UTF-8, which crash the Python scripts; `demo50.sh` drops them with `grep -ax '.*'`.

## Known issues and limitations

- **The original data is not included.** The thesis used a preprocessed dump of Polish Wikipedia (`plwiki-20160203-pages-articles.clean_phrases.txt.gz`), so the published numbers cannot be reproduced exactly.
- **Python 2 only.** `get_forms.py`, `sum_vectors.py` and `evaluate_wordnet.py` do not run on Python 3, so use the Docker image. `lowercase.py` and the scripts in `GloVe/eval/python/` also run on Python 3.
- **Wrong vector in `glove.c` (lines 608–609).** With the default `-model 2`, the context part of `*_words.txt` and `*_sumall.txt` reads `W_bf[ts2 + b]` instead of `W_ts[ts2 + b]`, so an unrelated base-form vector is added in place of the context tagset vector. The "base form + tagset" and "base form + tagset + GloVe word" results in the thesis were computed from these files. The weighted sums made by `sum_vectors.py` from `vectors_bf.txt` and `vectors_ts.txt` are not affected.
- **Wrong NULL check in `glove.c` (line 573):** after opening `*_sumall.txt` it checks `fout_words`, so a failure to open that file isn't caught.
- **`-Ofast`** in the upstream `GloVe/Makefile` implies `-ffast-math`, which allows the compiler to remove the NaN/Inf checks in the training loop. Recent clang also warns that `-Ofast` is deprecated.
- **The `glove` usage text** (run without arguments) does not list the new options. They are described under [Training on your own corpus](#training-on-your-own-corpus).
- **`run_tests_*.sh` are out of date.** They call `sum_vectors.py` without the `connect.txt` argument it gained in the final version, so they fail. Use the argument order shown above.
- **`demo50.sh` … `demo300.sh` don't create** `corpus_and_stuff/` or `vectors_<N>/`; create them first. `demo.sh` only trains (25 dimensions), and its evaluation branch never runs because `$CORPUS` is a path rather than `text8`.
- **`evaluate.py` crashes on very small vocabularies** (`need more than 0 values to unpack`) when no question of some category has all four words in the vocabulary. This is upstream behaviour.
- **`evaluate_wordnet.py` is untested here.** It has hardcoded paths from the university cluster, needs bhtsne, NLTK with Słowosieć data and a `word_bf_ts.txt` file that no script in the repository creates. It also never passes `n` to `evaluate_vectors()`, so the 5-, 10- and 20-neighbour results are all computed for 10 neighbours (`wordnet_results.txt` shows identical values). The thesis reports the 10-neighbour results.
- **`explore_vectors.ipynb` is untested here.** It uses a Python 2 kernel, a local bhtsne path and vector files from its working directory.
- **Words with ambiguous forms** get the combined tagset from the dictionary (e.g. `subst:pl:inst:m1+subst:pl:inst:m2`) regardless of context. The thesis lists context-based disambiguation as future work.

## Authors

- **Grzegorz Jurdziński** ([@gjurdzinski](https://github.com/gjurdzinski)): author
- Supervisor: dr Jan Chorowski
- Built on [GloVe](https://github.com/stanfordnlp/GloVe) by Jeffrey Pennington, Richard Socher and Christopher D. Manning, and on the [PoliMorfologik](https://github.com/morfologik/polimorfologik) dictionary by Marcin Miłkowski

## License

Apache License 2.0. See [LICENSE](LICENSE). The upstream GloVe code in `GloVe/` is © 2014 The Board of Trustees of The Leland Stanford Junior University, under the same license ([GloVe/LICENSE](GloVe/LICENSE)). Third-party material (the upstream GloVe code, the `iithesis.cls` thesis template, and the PoliMorfologik data downloaded by `make dictionary`) remains under its own terms.

## Project history

- **May–June 2016:** developed alone as a BSc thesis at the Institute of Computer Science, University of Wrocław, supervised by dr Jan Chorowski, and defended on 30 June 2016. The code was written by hand, without AI tools.
- **2017:** presented at the Theoretical Foundations of Machine Learning (TFML) 2017 conference at the Jagiellonian University, and published in Schedae Informaticae, vol. 25 (2016), pp. 127–138 (online in March 2017).
- **December 2026:** the repository was cleaned up for presentation with the help of AI (Claude Code). The source code was not modified. Changes made:
  - Rewrote the README. The 2016 README held working notes in Polish; their content is folded into this one, and the original is in the git history.
  - Added a Makefile with `build`, `image`, `dictionary`, `demo`, `shell` and `clean` targets, a Dockerfile with the Python 2.7 toolchain, and `tools/demo.sh`
  - Added the Apache-2.0 license
  - Extended `.gitignore`, and stopped tracking a stray binary (`GloVe/.bin`), an editor backup (`GloVe/eval/results_200.txt~`) and LaTeX byproducts (`latex/prezentacja/prezentacja.dvi`, `.nav`, `.snm`)
  - Restored `scripts/explore_vectors.ipynb` from its Jupyter autosave in `scripts/.ipynb_checkpoints/`; the notebook itself had been deleted in June 2016
