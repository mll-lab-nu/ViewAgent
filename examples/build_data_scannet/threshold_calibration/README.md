# Success-threshold calibration: the human study

The IVP success criterion (submitted pose within 0.5 m and 30 deg of the target, inclusive) is calibrated against
human judgments of whether two rendered views show the same place (paper App. A.4, Table 10). This folder prepares
that study in the default setting and scores it; the labelling itself is done by people.

| | |
|---|---|
| Paper | App. A.4, Table 10 (and the sentence in Sec. 2.3) |
| Input | IVP test dumps of two API models (`eval_zero_shot`), the ScanNet corpus, the ScanNet render service |
| Output | a study directory: `annotate.html` (one self-contained file), `items.json`, `key.json`, `page_manifest.json`, `images/`; after labelling `analysis/` (`table10.tex`, `results.json`, `summary.md`) |
| Cost | about 110 renders (one request at a time); per annotator about 20-25 minutes |

## Protocol

1. **Rollouts.** 100 test-split IVP episodes, 50 per model from the two API models evaluated in this setting
   (Gemini 3.1 Pro and GPT-5.1; the paper's study used Gemini 3.1 Pro and GPT-5.4 Pro). Per model 25 episodes pass
   and 25 fail the 0.5 m / 30 deg criterion (the paper: about half each). Of the failures, half are near misses
   (position error <= 1 m and rotation error <= 90 deg, i.e. inside the loosest threshold of the sweep) and half have
   larger errors, so every threshold of the sweep has examples on both sides; `--fail_near_frac -1` draws the
   failures uniformly instead. Only episodes that submitted a pose are eligible, and no test pair appears twice.
2. **Views.** The submitted pose is rendered with the evaluation renderer and intrinsics (Habitat-Sim mesh render,
   256 x 256, calibration K x 0.5): the view the environment would have shown at that pose. It is paired with the
   stored target view. Every parsed pose must reproduce the episode's logged errors, and a few targets re-rendered at
   their stored pose must equal the stored image bit for bit.
3. **Annotation.** Each screen shows the two views side by side as "View 1" / "View 2" (sides drawn per annotator),
   with no model name, error or outcome. Question: do these two views show the same place? Answers: *same place* /
   *different place*, plus an optional *unsure* tick. 4 practice screens (other episodes, not analysed) come first;
   10 study items come back a second time, sides swapped, at least 20 screens later (self-consistency). The order
   is drawn from the annotator ID. Answers stay in the browser's local storage (the page can be closed and resumed)
   and are downloaded as one JSON file.
4. **Scoring.** Human label = the first showing (majority over annotators; an even split is dropped by default).
   At each (t, r) of t in {0.25, 0.5, 0.75, 1.0} m x r in {30, 60, 90} deg the indicator "position error <= t and
   rotation error <= r" is a binary classifier of the label: precision, recall, F1, accuracy (Table 10). Also: matches
   / non-matches, Cohen's / Fleiss' kappa, repeat consistency, unsure share, results per model and stratum.

Who annotates and how many people is the authors' decision. The paper reports one expert annotator; two or three
give an agreement figure as well.

## Steps

```bash
STUDY=<new study dir>
python examples/build_data_scannet/threshold_calibration/sample.py \
  --dump gemini-3.1-pro=<Gemini IVP test dump> --dump gpt-5.1=<GPT-5.1 IVP test dump> \
  --corpus data/scannet --render_url http://127.0.0.1:10100 --out $STUDY
python examples/build_data_scannet/threshold_calibration/build_page.py $STUDY
# send $STUDY/annotate.html to each annotator; collect the downloaded same_place_<id>_<time>.json files
python examples/build_data_scannet/threshold_calibration/analyze.py $STUDY same_place_*.json
```

A dump directory holds one sub-directory per episode with `metrics.json` and `assistant_texts.json` (the VAGEN
evaluator's layout). `--corpus` is the corpus whose IVP test file the dumps were run on.

## What the annotators read (shown on the page's first screen, also in Chinese)

> Each screen shows two images rendered from a 3D scan of an indoor room. Decide whether they show the same place:
> answer *Same place* if the two images show the same part of the room from approximately the same viewpoint, so that
> someone asked to go to where one image was taken would accept the other image's position and viewing direction as
> having arrived there. Otherwise answer *Different place*.
> - Judge the viewpoint: where the camera stands and where it looks. Seeing some of the same objects is not enough if
>   they are seen from a clearly different position, distance or direction.
> - White areas are parts the scan does not cover; ignore them as such, but they still tell you where the camera looks.
> - There is no time limit; most people take a few seconds per screen. Go with your first considered judgment. If you
>   are unsure, still choose an answer and tick *unsure*.
> - The first 4 screens are practice and are not analysed. Then come 110 screens (some images may appear twice). It
>   takes about 20-25 minutes.
> - Keys: F same place, J different place, U unsure on/off, Backspace previous screen. Answers are saved in the browser
>   as you go; you can close the page and resume later in the same browser.
> - At the end, press *Download results* and send the downloaded file to the study coordinator.

Time per annotator: 114 screens at about 5-10 s each plus reading the instructions, about 20-25 minutes.

ScanNet's terms do not allow redistributing renders of the scans: the study directory (images and the page that embeds
them) is not part of this repository.
