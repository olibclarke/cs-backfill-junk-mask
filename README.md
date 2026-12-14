# Backfill foil junk masks in CryoSPARC

CryoSPARC's Micrograph Junk Detector can label the rim of a foil hole while leaving the support beyond it clear. [`cs_backfill_junk_fill.py`](cs_backfill_junk_fill.py) finds curved rim fragments and fills the convex side. A rim can span several junk categories, including carbon/gold and extrinsic ice.

![Before and after on two experimental micrographs, with existing junk in orange and the new gold-side backfill in cyan.](docs/before-after.png)

Orange marks existing active junk and cyan marks the added fill. The first rim is mostly extrinsic ice and qualifies automatically. The second example uses a 4% edge-gap tolerance.

## Run

Use Python 3.10+ on a machine with access to the CryoSPARC project directory. Install the CryoSPARC Tools minor version that matches your server. These commands are for CryoSPARC 5.1.

```bash
python -m pip install 'cryosparc-tools>=5.1,<5.2' numpy scipy
python -m cryosparc.tools login
```

Start with a job ID to preview repairs.

```bash
python cs_backfill_junk_fill.py j123 --dry-run
```

The script prompts when the project or compatible exposure output is ambiguous. When publishing, it also resolves the output workspace from the source job and prompts when a choice is needed. The full positional syntax is `[PROJECT [WORKSPACE]] JOB[:OUTPUT]`. To specify the target explicitly and write a CSV report for a pilot, run the following command.

```bash
python cs_backfill_junk_fill.py P1 W1 J123:exposures \
  --max-exposures 100 --dry-run --report pilot.csv
```

Omit `--dry-run` to publish an External job with a native `micrographs` output. It references the original images, preserves the existing label values, and activates labels involved in the repaired region when needed. Connect it to a job such as Patch CTF Estimation and enable **Use junk mask**. An existing `~/instance_info.json` also works. Use `--instance-info` for another connection file or `--project-dir` for an alternate project mount. [CryoSPARC junk-masking guide](https://guide.cryosparc.com/processing-data/tutorials-and-case-studies/tutorial-junk-masking-during-preprocessing-v5.1+)

## Geometry and speed

The script pools non-background labels and can group two to four crescents of a circular or elliptical hole. If other labels obscure the rim, it can try individual classes or smaller combinations. A qualifying rim must cover at least **2% of the primary label grid** by default, counting its linked fragments together. Use `--min-rim-percent 0.5` for thinner rims or `--min-rim-percent 0` to disable the cutoff. Use `--edge-gap-fraction` to set how far a rim can stop short of the detector edge. Ambiguous geometry and isolated closed rims are skipped.

The earlier carbon/gold-only implementation gave these rough CPU timings on **34,673 experimental micrographs**. CryoSPARC setup added about six seconds. The current mixed-label scan may open a different number of masks.

| Carbon/gold cutoff in earlier version | Primary masks opened | Scan time |
| --- | ---: | ---: |
| 0% | 6,247 | 108–148 s |
| 0.5% | 2,745 | 5–14 s |
| 2% | 389 | ~0.9 s in one warm run |
