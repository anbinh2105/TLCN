# Paired Evaluation ? Validation 2024

- Validation run: `final_v1_validation_2024_001`
- Split: Validation 2024; 36/36 cells SUCCESS; 8,512 evaluated samples per cell; coverage 100%.
- Training checkpoint SHA-256: `9e3d2044bfdcb16592b4418016eea302bef6c8993c7da2864df094b57ab5e6c4`
- Training Plan SHA-256: `166dfd8806ca2838dc37a91751ebb4c41ad6aa849dc572456888259cf47f10d6`
- Frozen selections SHA-256: `f89a829b714ec40fab0f4c64aa6a9ba210e06cdca184e0ae07a326282da536a8`
- Split manifest identity: `9ea34b2fdc6b32437585859c81ad6db5bbd6df6dab5381f5e65c213508d32cf0`
- `test_accessed`: `false` in the validated checkpoint. This analysis read only the Validation run outputs and the verified Training checkpoint/model artifacts; it did not open Test data.

## Ki?m tra integrity v? paired cohort

- Validation checkpoint envelope checksum and schema: PASS.
- All 36 predictions/metrics envelopes, paths, output hashes, model bindings, preprocessing bindings and recomputed metrics: PASS.
- Training checkpoint and all 36 model artifacts re-verified through the existing read-only plan/artifact verifier: PASS.
- For each horizon, all 12 cells have exactly the same 8,512 unique sample keys and identical values for all `SAMPLE_COLUMNS`, including target and target-validity fields: PASS.
- Per-horizon ordered row-key digest:

| Horizon | Paired samples | Ordered row-key SHA-256 |
|---|---:|---|
| +1h | 8512 | `37a21086caa512a5626632ab1318319344527fc2bd502856b7cc5ec6848b6153` |
| +3h | 8512 | `b9d9eba368c711a7c0b02e92863e56e3bd235a2ec950bf507324078af519a600` |
| +6h | 8512 | `d9340c3926d45ad58c80adf13d617c6116f9ab3a0ba4ab6edde19367531ec73e` |

## X?p h?ng paired theo horizon

X?p theo MAE t?ng d?n. ?MAE/RMSE/R? ???c t?nh so v?i cell ??ng ??u c?ng horizon; c?c cell d?ng chung target v? sample keys. ??y l? k?t qu? m? t? tr?n Validation, ch?a ch?t model selection.

| Horizon | H?ng | Task | MAE | RMSE | R? | Coverage | N | ?MAE so v?i ??u b?ng |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| +1h | 1 | `svr__core__1` | 0.0704779634273 | 0.124046882542 | 0.963546306361 | 100.0% | 8512 | 0 |
| +1h | 2 | `xgboost__core__1` | 0.0706030732429 | 0.101915946368 | 0.975393258107 | 100.0% | 8512 | 0.00012510981564 |
| +1h | 3 | `xgboost__extended__1` | 0.0739266788549 | 0.108987327855 | 0.971860145983 | 100.0% | 8512 | 0.00344871542761 |
| +1h | 4 | `svr__minimal__1` | 0.0745535252333 | 0.146123135548 | 0.949416625747 | 100.0% | 8512 | 0.00407556180597 |
| +1h | 5 | `svr__extended__1` | 0.0769019687313 | 0.12471542569 | 0.963152317584 | 100.0% | 8512 | 0.00642400530401 |
| +1h | 6 | `random_forest__core__1` | 0.0838808524709 | 0.117101492687 | 0.967514115735 | 100.0% | 8512 | 0.0134028890436 |
| +1h | 7 | `mlp__minimal__1` | 0.084576697015 | 0.128465951948 | 0.960902777171 | 100.0% | 8512 | 0.0140987335877 |
| +1h | 8 | `xgboost__minimal__1` | 0.0896863795182 | 0.134148246154 | 0.957367595401 | 100.0% | 8512 | 0.0192084160909 |
| +1h | 9 | `mlp__extended__1` | 0.0911815685262 | 0.121882826317 | 0.964807115553 | 100.0% | 8512 | 0.0207036050989 |
| +1h | 10 | `random_forest__extended__1` | 0.0916951867945 | 0.126882204511 | 0.961860827848 | 100.0% | 8512 | 0.0212172233672 |
| +1h | 11 | `random_forest__minimal__1` | 0.111243789363 | 0.156278238151 | 0.942141543524 | 100.0% | 8512 | 0.0407658259356 |
| +1h | 12 | `mlp__core__1` | 0.12517030139 | 0.159329806384 | 0.93985993579 | 100.0% | 8512 | 0.054692337963 |
| +3h | 1 | `svr__core__3` | 0.0921515198597 | 0.130759858612 | 0.959494059979 | 100.0% | 8512 | 0 |
| +3h | 2 | `xgboost__core__3` | 0.107817725397 | 0.138412439409 | 0.954614191506 | 100.0% | 8512 | 0.0156662055374 |
| +3h | 3 | `svr__extended__3` | 0.11327696303 | 0.163588937991 | 0.936601687727 | 100.0% | 8512 | 0.0211254431702 |
| +3h | 4 | `svr__minimal__3` | 0.115713995887 | 0.184065959179 | 0.919736741466 | 100.0% | 8512 | 0.023562476027 |
| +3h | 5 | `xgboost__extended__3` | 0.123334520175 | 0.163961830691 | 0.936312331832 | 100.0% | 8512 | 0.0311830003153 |
| +3h | 6 | `random_forest__core__3` | 0.124108508799 | 0.159759589006 | 0.939535049748 | 100.0% | 8512 | 0.0319569889397 |
| +3h | 7 | `random_forest__extended__3` | 0.133826543788 | 0.172399513811 | 0.929588774357 | 100.0% | 8512 | 0.0416750239278 |
| +3h | 8 | `xgboost__minimal__3` | 0.162975472479 | 0.225042068129 | 0.880023206355 | 100.0% | 8512 | 0.0708239526192 |
| +3h | 9 | `mlp__core__3` | 0.184183746774 | 0.225978516409 | 0.879022630565 | 100.0% | 8512 | 0.0920322269147 |
| +3h | 10 | `mlp__extended__3` | 0.188605097604 | 0.234526711447 | 0.869696986875 | 100.0% | 8512 | 0.0964535777442 |
| +3h | 11 | `random_forest__minimal__3` | 0.192939831452 | 0.253153184609 | 0.848177331383 | 100.0% | 8512 | 0.100788311592 |
| +3h | 12 | `mlp__minimal__3` | 0.203161417682 | 0.269795871495 | 0.827559040774 | 100.0% | 8512 | 0.111009897822 |
| +6h | 1 | `svr__core__6` | 0.112928898042 | 0.161998926528 | 0.937828105104 | 100.0% | 8512 | 0 |
| +6h | 2 | `svr__minimal__6` | 0.128052167167 | 0.200061703505 | 0.905180479323 | 100.0% | 8512 | 0.0151232691241 |
| +6h | 3 | `mlp__minimal__6` | 0.134197982867 | 0.204220066655 | 0.901197790246 | 100.0% | 8512 | 0.0212690848247 |
| +6h | 4 | `svr__extended__6` | 0.144169607227 | 0.211341521858 | 0.894186886976 | 100.0% | 8512 | 0.0312407091848 |
| +6h | 5 | `xgboost__core__6` | 0.161351441656 | 0.207007861578 | 0.898481893497 | 100.0% | 8512 | 0.0484225436138 |
| +6h | 6 | `mlp__extended__6` | 0.161563863441 | 0.227367125539 | 0.877531281549 | 100.0% | 8512 | 0.0486349653982 |
| +6h | 7 | `xgboost__minimal__6` | 0.198055562073 | 0.264516626132 | 0.83424151066 | 100.0% | 8512 | 0.0851266640303 |
| +6h | 8 | `random_forest__core__6` | 0.201822237107 | 0.252877015023 | 0.848508403127 | 100.0% | 8512 | 0.0888933390651 |
| +6h | 9 | `xgboost__extended__6` | 0.204141421969 | 0.276344822125 | 0.819085867558 | 100.0% | 8512 | 0.0912125239261 |
| +6h | 10 | `random_forest__extended__6` | 0.215571455716 | 0.274801389612 | 0.821101096083 | 100.0% | 8512 | 0.102642557674 |
| +6h | 11 | `random_forest__minimal__6` | 0.22157094399 | 0.284896380322 | 0.807715758437 | 100.0% | 8512 | 0.108642045947 |
| +6h | 12 | `mlp__core__6` | 0.240521911252 | 0.300008798455 | 0.786775151812 | 100.0% | 8512 | 0.12759301321 |

## ?nh h??ng m? t? c?a feature set

B?ng d??i so s?nh MAE theo feature set trong c?ng thu?t to?n/horizon (c?ng 8,512 m?u). ? ???c t?nh so v?i Minimal. Kh?ng d?ng b?ng n?y ?? ??ng b?ng selection.

| Horizon | Thu?t to?n | Minimal MAE | Core MAE | ? Core | Extended MAE | ? Extended | Feature set MAE th?p nh?t |
|---:|---|---:|---:|---:|---:|---:|---|
| +1h | random_forest | 0.111243789363 | 0.0838808524709 | -0.027362936892 | 0.0916951867945 | -0.0195486025684 | core |
| +1h | xgboost | 0.0896863795182 | 0.0706030732429 | -0.0190833062752 | 0.0739266788549 | -0.0157597006632 | core |
| +1h | svr | 0.0745535252333 | 0.0704779634273 | -0.00407556180597 | 0.0769019687313 | +0.00234844349803 | core |
| +1h | mlp | 0.084576697015 | 0.12517030139 | +0.0405936043753 | 0.0911815685262 | +0.00660487151123 | minimal |
| +3h | random_forest | 0.192939831452 | 0.124108508799 | -0.0688313226526 | 0.133826543788 | -0.0591132876644 | core |
| +3h | xgboost | 0.162975472479 | 0.107817725397 | -0.0551577470818 | 0.123334520175 | -0.0396409523039 | core |
| +3h | svr | 0.115713995887 | 0.0921515198597 | -0.023562476027 | 0.11327696303 | -0.00243703285682 | core |
| +3h | mlp | 0.203161417682 | 0.184183746774 | -0.0189776709076 | 0.188605097604 | -0.014556320078 | core |
| +6h | random_forest | 0.22157094399 | 0.201822237107 | -0.0197487068823 | 0.215571455716 | -0.00599948827346 | core |
| +6h | xgboost | 0.198055562073 | 0.161351441656 | -0.0367041204165 | 0.204141421969 | +0.00608585989582 | core |
| +6h | svr | 0.128052167167 | 0.112928898042 | -0.0151232691241 | 0.144169607227 | +0.0161174400606 | core |
| +6h | mlp | 0.134197982867 | 0.240521911252 | +0.106323928385 | 0.161563863441 | +0.0273658805735 | minimal |

## Pham vi so sanh

Bao cao nay so sanh paired giua 36 cau hinh ML tren cung sample keys va cung target cho tung horizon. Cac bang xep hang va chenh lech MAE o tren duoc giu nguyen nhu ket qua Validation 2024; day la ket qua mo ta, chua phai quyet dinh dong bang Model Selection. Khong co ket luan so sanh voi phuong phap ngoai pham vi TLCN Final V1.

## Trạng thái

**PAIRED_EVALUATION: PASS** cho 36 cấu hình ML: các cell trên cùng horizon dùng chung sample keys và target, 8.512 mẫu mỗi cell. Báo cáo giữ nguyên metrics và model identity gốc; không chạy lại inference, không đọc Test 2025 và không sửa checkpoint hoặc predictions gốc.
