# data/

Everything the code reads. Scripts and the notebook find this folder automatically.

| Path | What it is | Source / licence |
|---|---|---|
| `Test.csv` | 1,500 test windows (15 minutes x 25 bands, dB). **Inference only.** | Zindi challenge files |
| `sample_submission.csv` | Submission format | Zindi |
| `maritime_starter_notebook.ipynb` | Organisers' starter (constant baseline, `minute_band_power`) | Zindi |
| `South_African_Real_Acoustics/` | Released 10-station archive, one Parquet per station | Zindi, challenge terms only |
| `vtuad/vtuad_strict_vessel_refs.npz` | 487 VTUAD v1.3.2 strict-scenario vessel clips as minute x 25-band linear power, with hull id and vessel type | VTUAD v1.3.2, CC BY 4.0, doi:10.5281/zenodo.23037895 (Ocean Networks Canada recordings) |
| `vtuad/vtuad_registry.tsv` | clip index, hull id, vessel type for every strict-scenario clip | VTUAD v1.3.2 metadata |
| `vtuad_1min_bands.npz`, `vtuad_1min_meta.csv` | 26 VTUAD clips converted for the notebook solution | VTUAD v1.3.2, CC BY 4.0 |

The competition data must not leave the team or be shared publicly while the challenge runs. Keep this repository private.
