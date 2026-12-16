# Backfill foil junk masks in CryoSPARC

`cs_backfill_junk_fill.py` fills the gold-side area outside a detected hole rim. Carbon/gold, ice labels, and mixed rims all qualify. The original micrographs stay intact.

![Two before-and-after micrographs. Orange shows existing junk and cyan shows the added fill.](docs/before-after.png)

## Run

Use Python 3.10+ on a machine with access to the CryoSPARC project directory. Install the CryoSPARC Tools version that matches your server. For CryoSPARC 5.1, run the following commands.

```bash
python -m pip install 'cryosparc-tools>=5.1,<5.2' numpy scipy
python -m cryosparc.tools login
python cs_backfill_junk_fill.py P1 W1 j123 --dry-run --report pilot.csv
```

Specify the project, destination workspace, and source job. In a terminal, choose the output if prompted, then select the mask categories and minimum area. Press Enter at both filter prompts to keep all masks.

A qualifying rim must cover at least **2%** of the label grid by default. Use `--min-rim-percent` to change the cutoff.

Omit `--dry-run` to create a CryoSPARC External job. Connect its `micrographs` output to a junk-aware job and enable **Use junk mask**. [CryoSPARC junk-masking guide](https://guide.cryosparc.com/processing-data/tutorials-and-case-studies/tutorial-junk-masking-during-preprocessing-v5.1+)

## Filter masks after backfill

To keep only extrinsic ice regions larger than **250,000 Å²**, choose `extrinsic_ice` and enter `250000`. For multiple categories, enter their numbers separated by commas.

For an unattended dry run, specify the output and filters directly.

```bash
python cs_backfill_junk_fill.py P1 W1 J123:exposures --dry-run \
  --keep-categories extrinsic-ice --min-component-area-a2 250000
```

Either filter works on its own. Filtering applies to each connected region on every inspected micrograph. A second pass repairs gaps left by mixed labels and rechecks the remaining rims.

## Timing

With the default 2% rim cutoff and filtering off, the script skipped 29,043 of 34,673 primary masks without opening their files. The first serial CPU dry run took **4 min 45 s**. Repeat runs took **31 s** serial or **21 s** with the default four workers, including about 6 s of CryoSPARC setup. Filtering reads every selected mask.
