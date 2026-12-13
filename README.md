# Backfill carbon/gold junk masks in CryoSPARC

CryoSPARC's Micrograph Junk Detector can label the rim of a foil hole while leaving the support beyond it clear. [`cs_backfill_junk_fill.py`](cs_backfill_junk_fill.py) finds curved rim fragments and adds carbon/gold labels to clear pixels on the convex side.

![Before and after on two experimental micrographs, with existing junk in orange and the new gold-side backfill in cyan.](docs/before-after.png)

Orange marks existing active junk and cyan marks newly added carbon/gold. The first example uses an explicitly selected extrinsic-ice rim. The second uses a 4% edge-gap tolerance.

## Run

Use Python 3.10+ on a machine with access to the CryoSPARC project directory. Install the CryoSPARC Tools minor version that matches your server. These commands install the tools and log in for a CryoSPARC 5.1 server.

```bash
python -m pip install 'cryosparc-tools>=5.1,<5.2' numpy scipy
python -m cryosparc.tools login
```

Pass the project, output workspace, and an annotated exposure output. For a quick pilot, inspect up to 100 exposures and save the proposed additions to a CSV.

```bash
python cs_backfill_junk_fill.py P1 W1 J123:exposures \
  --max-exposures 100 --dry-run --report pilot.csv
```

Omit `--dry-run` to publish a new External job. Its `micrographs` output retains all input exposures and references the original images. Connect it to a job such as Patch CTF Estimation, enable **Use junk mask**, and ensure carbon/gold is selected as junk. An existing `~/instance_info.json` also works. Use `--instance-info` for a different connection file or `--project-dir` for an alternate project mount. [CryoSPARC junk-masking guide](https://guide.cryosparc.com/processing-data/tutorials-and-case-studies/tutorial-junk-masking-during-preprocessing-v5.1+)

## Geometry and speed

The default cutoff requires **more than 2%** existing carbon/gold on the primary label grid. Use `--min-carbon-gold-percent 0.5` for thinner rims or `--min-carbon-gold-percent 0` to consider every positive-area mask. Direct Micrograph Junk Detector outputs provide label statistics that let the script skip many mask reads.

The script supports a single bowed rim and can group two to four crescents from the same circular or elliptical hole. It skips ambiguous geometry and isolated closed rims. `--edge-gap-fraction` tunes how far a rim can stop short of the detector boundary. If a particular support rim was visually confirmed to be mislabeled as extrinsic ice, select that exposure with `--extrinsic-ice-edge UID`. The option uses the extrinsic-ice rim to locate the edge and adds carbon/gold labels only to clear pixels.

CPU dry runs on **34,673 experimental micrographs** gave these rough scan times. CryoSPARC setup took about six seconds per run. File caches affect the timings.

| Carbon/gold cutoff | Primary masks opened | Scan time |
| --- | ---: | ---: |
| 0% | 6,247 | 108–148 s |
| 0.5% | 2,745 | 5–14 s |
| 2% | 389 | ~0.9 s in one warm run |

Run `python -m unittest -v` for the offline regression suite.
