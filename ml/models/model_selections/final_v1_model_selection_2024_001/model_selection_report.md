# Final V1 Model Selection ? Frozen

- Selection ID: `final_v1_model_selection_2024_001`
- Schema: `tlcn.final_v1_model_selection_manifest` v1 (manifest version 1.0.0)
- Manifest payload SHA-256: `29603b636a57720cb4465731d08ea7947e03e960d535675204d792805c570aee`
- Validation: `final_v1_validation_2024_001`, 36/36 SUCCESS, 8,512 unique paired samples per horizon; target year 2024.
- Rule: RMSE ascending at full precision; MAE breaks only exact RMSE ties; R? is supporting. Quarterly stability is risk evidence, not automatic exclusion.
- Test 2025: not accessed.

## Frozen selections and top three by RMSE

| Horizon | Rank | Model / feature set | MAE | RMSE | R? | N |
|---|---:|---|---:|---:|---:|---:|
| +1h | 1 | xgboost / core | 0.0706030732429401 | 0.101915946367722 | 0.975393258106672 | 8512 |
| +1h | 2 | xgboost / extended | 0.0739266788549065 | 0.108987327854673 | 0.971860145983455 | 8512 |
| +1h | 3 | random_forest / core | 0.0838808524709222 | 0.117101492687391 | 0.967514115734905 | 8512 |
| +3h | 1 | svr / core | 0.0921515198597136 | 0.130759858611749 | 0.959494059978592 | 8512 |
| +3h | 2 | xgboost / core | 0.107817725397135 | 0.138412439409196 | 0.954614191506106 | 8512 |
| +3h | 3 | random_forest / core | 0.12410850879945 | 0.159759589006334 | 0.939535049748391 | 8512 |
| +6h | 1 | svr / core | 0.112928898042417 | 0.161998926527779 | 0.937828105104149 | 8512 |
| +6h | 2 | svr / minimal | 0.128052167166564 | 0.200061703504554 | 0.905180479322645 | 8512 |
| +6h | 3 | mlp / minimal | 0.134197982867068 | 0.204220066655449 | 0.901197790245594 | 8512 |

## Quarterly stability diagnostics

### +1h
- xgboost__core__1: Q1 n=2181: RMSE 0.093286, MAE 0.071146, Q2 n=2131: RMSE 0.087219, MAE 0.067425, Q3 n=2086: RMSE 0.106918, MAE 0.072524, Q4 n=2114: RMSE 0.117882, MAE 0.071350
- xgboost__extended__1: Q1 n=2181: RMSE 0.086496, MAE 0.066295, Q2 n=2131: RMSE 0.091113, MAE 0.067821, Q3 n=2086: RMSE 0.117315, MAE 0.078083, Q4 n=2114: RMSE 0.134759, MAE 0.083854
- random_forest__core__1: Q1 n=2181: RMSE 0.111719, MAE 0.086470, Q2 n=2131: RMSE 0.104297, MAE 0.079943, Q3 n=2086: RMSE 0.124459, MAE 0.084608, Q4 n=2114: RMSE 0.126836, MAE 0.084461
### +3h
- svr__core__3: Q1 n=2181: RMSE 0.105309, MAE 0.082548, Q2 n=2131: RMSE 0.115482, MAE 0.081283, Q3 n=2086: RMSE 0.152354, MAE 0.105752, Q4 n=2114: RMSE 0.145109, MAE 0.099595
- xgboost__core__3: Q1 n=2181: RMSE 0.149530, MAE 0.117182, Q2 n=2131: RMSE 0.133261, MAE 0.107608, Q3 n=2086: RMSE 0.138317, MAE 0.105867, Q4 n=2114: RMSE 0.131500, MAE 0.100293
- random_forest__core__3: Q1 n=2181: RMSE 0.176118, MAE 0.138429, Q2 n=2131: RMSE 0.147123, MAE 0.119235, Q3 n=2086: RMSE 0.158377, MAE 0.118794, Q4 n=2114: RMSE 0.155556, MAE 0.119492
### +6h
- svr__core__6: Q1 n=2181: RMSE 0.137342, MAE 0.106098, Q2 n=2131: RMSE 0.141104, MAE 0.104716, Q3 n=2086: RMSE 0.175699, MAE 0.120651, Q4 n=2114: RMSE 0.188884, MAE 0.120636
- svr__minimal__6: Q1 n=2181: RMSE 0.147701, MAE 0.110196, Q2 n=2131: RMSE 0.168279, MAE 0.117467, Q3 n=2086: RMSE 0.242210, MAE 0.150683, Q4 n=2114: RMSE 0.228512, MAE 0.134814
- mlp__minimal__6: Q1 n=2181: RMSE 0.149355, MAE 0.118227, Q2 n=2131: RMSE 0.198847, MAE 0.134256, Q3 n=2086: RMSE 0.241031, MAE 0.151580, Q4 n=2114: RMSE 0.218471, MAE 0.133465

SVR/Core +3h has quarterly rank risk: XGBoost/Core RMSE is lower in Q3 and Q4. The approved annual RMSE decision is retained; quarterly diagnostics do not automatically exclude it.

## Provenance

- Training checkpoint SHA-256: `9e3d2044bfdcb16592b4418016eea302bef6c8993c7da2864df094b57ab5e6c4`
- Training Plan SHA-256: `166dfd8806ca2838dc37a91751ebb4c41ad6aa849dc572456888259cf47f10d6`
- Validation checkpoint SHA-256: `dfcea9712629bf6f6ec48da4c177ca2d44f88f37d0e14440ee838630149d0101`
- Frozen selection SHA-256: `f89a829b714ec40fab0f4c64aa6a9ba210e06cdca184e0ae07a326282da536a8`
- Full 36-cell metrics and evidence hashes are in the checksummed manifest.
