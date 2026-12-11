# How to run `A2_MedMNISTPlus_Reproduction.ipynb`

## Kaggle (recommended)
1. kaggle.com, then **Create -> New Notebook**. Then **File -> Import Notebook** and upload `A2_MedMNISTPlus_Reproduction.ipynb`.
2. In the right panel, open **Session options**:
   - **Accelerator:** GPU T4 x2 (or T4 x1)
   - **Internet:** On. This needs a phone-verified Kaggle account. The data downloads from Zenodo.
3. **Smoke test:** leave `MODE = "smoke"` and click **Run All** (about 10-15 min). Send back:
   - the zip `/kaggle/working/outputs_smoke_paper-knn-resize-improved.zip` (Output panel, or the file browser under `/kaggle/working`);
   - the printed line `PROJECTED GPU TIME for MODE='full' ...`.
4. **Full run.** Set `MODE = "full"`. If the projection is over about 5 h, split the work into two sessions run side by side, each with its own copy of the notebook:
   - copy 1: `PARTS = ["paper", "knn"]`
   - copy 2: `PARTS = ["resize", "improved"]`

   Then click **Save Version -> Save & Run All (Commit)**. A commit keeps running after you close the browser, for up to 12 h, and keeps the output files.
5. When the version finishes, open it, go to **Output**, download the zip(s), and send them to me. Also send the commit's log: **Version -> Logs -> Download**.

## Colab
Runtime -> Change runtime type -> **T4 GPU** -> Run all. To survive disconnects, mount Drive first and set `OUT_ROOT = "/content/drive/MyDrive/a2_runs"`. Finished runs are skipped, and an unfinished run resumes from its last completed epoch.

## What to send back
- Every `*.zip` produced.
- The notebook itself, with its outputs saved (File -> Download notebook). This is the execution evidence.
