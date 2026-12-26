# Experimental Report — Bearing Fault Detection (CWRU)

Generated: `2026-12-25T10:50:02.557463+00:00`

> **Methodological Notice:** Protocol C (`C_naive_random_leaky_contrast`) splits windows from the same recordings across train and test and is included **strictly as a diagnostic baseline** to measure leakage inflation. Do not cite Protocol C as evidence of generalization.

## 1. Dataset Summary
- Included recordings: **40**
- Excluded recordings: **24** (`{'non_primary_subset': 24}`)
- Class recording counts: `{'Ball': 12, 'InnerRace': 12, 'Normal': 4, 'OuterRace': 12}`
- Recording imbalance ratio: `3.0:1`

## 2. Leakage Verification
- Total splits audited: **14**
- All non-diagnostic splits clean (zero recording ID overlap, zero signal hash overlap, zero held-out diameter in train): **True**

## 3. Model Comparison (All Protocols)

| split_name | model_name | cv_f1_macro | train_f1_macro | win_acc | win_bal_acc | win_f1_macro | rec_acc | rec_acc_wilson_95_ci | rec_f1_macro | normal_rec_recall | misclassified_rec_count | train_time_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| protocol_a_test_load_3hp | dummy_most_frequent | — | 0.117 | 0.3005 | 0.25 | 0.1155 | 0.3 | [0.1078, 0.6032] | 0.1154 | 0.0 | 7 | 0.0007 |
| protocol_a_test_load_3hp | random_forest | 0.9168 | 1.0 | 0.8795 | 0.8997 | 0.9019 | 1.0 | [0.7225, 1.0] | 1.0 | 1.0 | 0 | 14.9094 |
| protocol_a_test_load_3hp | svm_rbf | 0.9094 | 1.0 | 0.9015 | 0.9181 | 0.9199 | 0.9 | [0.5958, 0.9821] | 0.9143 | 1.0 | 1 | 0.7432 |
| protocol_b_holdout_007mil_n0 | dummy_most_frequent | — | 0.1145 | 0.319 | 0.25 | 0.1209 | 0.3077 | [0.1268, 0.5763] | 0.1176 | 0.0 | 9 | 0.0006 |
| protocol_b_holdout_007mil_n0 | random_forest | 0.9163 | 1.0 | 0.3673 | 0.4048 | 0.4221 | 0.3846 | [0.1771, 0.6448] | 0.5 | 1.0 | 8 | 14.2661 |
| protocol_b_holdout_007mil_n0 | svm_rbf | 0.9518 | 1.0 | 0.9605 | 0.75 | 0.7355 | 0.9231 | [0.6669, 0.9863] | 0.7222 | 0.0 | 1 | 0.6631 |
| protocol_b_holdout_007mil_n1 | dummy_most_frequent | — | 0.1161 | 0.3067 | 0.25 | 0.1174 | 0.3077 | [0.1268, 0.5763] | 0.1176 | 0.0 | 9 | 0.0006 |
| protocol_b_holdout_007mil_n1 | random_forest | 0.9133 | 1.0 | 0.4984 | 0.5933 | 0.5895 | 0.4615 | [0.2321, 0.7086] | 0.5556 | 1.0 | 7 | 14.3738 |
| protocol_b_holdout_007mil_n1 | svm_rbf | 0.8686 | 0.9997 | 0.8012 | 0.839 | 0.8201 | 0.7692 | [0.4974, 0.9182] | 0.7818 | 1.0 | 3 | 0.7167 |
| protocol_b_holdout_007mil_n2 | dummy_most_frequent | — | 0.1161 | 0.3067 | 0.25 | 0.1174 | 0.3077 | [0.1268, 0.5763] | 0.1176 | 0.0 | 9 | 0.0006 |
| protocol_b_holdout_007mil_n2 | random_forest | 0.9242 | 1.0 | 0.5062 | 0.5997 | 0.5802 | 0.4615 | [0.2321, 0.7086] | 0.5278 | 1.0 | 7 | 14.026 |
| protocol_b_holdout_007mil_n2 | svm_rbf | 0.8675 | 0.9997 | 0.8044 | 0.8416 | 0.8237 | 0.7692 | [0.4974, 0.9182] | 0.7818 | 1.0 | 3 | 0.6959 |
| protocol_b_holdout_007mil_n3 | dummy_most_frequent | — | 0.1161 | 0.3067 | 0.25 | 0.1174 | 0.3077 | [0.1268, 0.5763] | 0.1176 | 0.0 | 9 | 0.0006 |
| protocol_b_holdout_007mil_n3 | random_forest | 0.9221 | 1.0 | 0.499 | 0.5939 | 0.5725 | 0.4615 | [0.2321, 0.7086] | 0.5278 | 1.0 | 7 | 13.9083 |
| protocol_b_holdout_007mil_n3 | svm_rbf | 0.8685 | 0.9997 | 0.8084 | 0.8448 | 0.828 | 0.7692 | [0.4974, 0.9182] | 0.7818 | 1.0 | 3 | 0.6672 |
| protocol_b_holdout_014mil_n0 | dummy_most_frequent | — | 0.1145 | 0.3204 | 0.25 | 0.1213 | 0.3077 | [0.1268, 0.5763] | 0.1176 | 0.0 | 9 | 0.0006 |
| protocol_b_holdout_014mil_n0 | random_forest | 0.9587 | 1.0 | 0.3558 | 0.4963 | 0.3596 | 0.3846 | [0.1771, 0.6448] | 0.375 | 1.0 | 8 | 10.8528 |
| protocol_b_holdout_014mil_n0 | svm_rbf | 1.0 | 1.0 | 0.2631 | 0.2389 | 0.1406 | 0.3077 | [0.1268, 0.5763] | 0.1176 | 0.0 | 9 | 0.4111 |
| protocol_b_holdout_014mil_n1 | dummy_most_frequent | — | 0.1161 | 0.308 | 0.25 | 0.1177 | 0.3077 | [0.1268, 0.5763] | 0.1176 | 0.0 | 9 | 0.0006 |
| protocol_b_holdout_014mil_n1 | random_forest | 0.9579 | 1.0 | 0.3729 | 0.4899 | 0.3453 | 0.3846 | [0.1771, 0.6448] | 0.375 | 1.0 | 8 | 10.6037 |
| protocol_b_holdout_014mil_n1 | svm_rbf | 0.9103 | 1.0 | 0.3191 | 0.4464 | 0.2951 | 0.3846 | [0.1771, 0.6448] | 0.375 | 1.0 | 8 | 0.4199 |
| protocol_b_holdout_014mil_n2 | dummy_most_frequent | — | 0.1161 | 0.308 | 0.25 | 0.1177 | 0.3077 | [0.1268, 0.5763] | 0.1176 | 0.0 | 9 | 0.0007 |
| protocol_b_holdout_014mil_n2 | random_forest | 0.9577 | 1.0 | 0.3729 | 0.4899 | 0.3438 | 0.3846 | [0.1771, 0.6448] | 0.375 | 1.0 | 8 | 10.5926 |
| protocol_b_holdout_014mil_n2 | svm_rbf | 0.9336 | 1.0 | 0.3178 | 0.4453 | 0.2937 | 0.3846 | [0.1771, 0.6448] | 0.375 | 1.0 | 8 | 0.4434 |
| protocol_b_holdout_014mil_n3 | dummy_most_frequent | — | 0.1161 | 0.308 | 0.25 | 0.1177 | 0.3077 | [0.1268, 0.5763] | 0.1176 | 0.0 | 9 | 0.0006 |
| protocol_b_holdout_014mil_n3 | random_forest | 0.9575 | 1.0 | 0.3729 | 0.4899 | 0.3438 | 0.3846 | [0.1771, 0.6448] | 0.375 | 1.0 | 8 | 10.5812 |
| protocol_b_holdout_014mil_n3 | svm_rbf | 0.9215 | 1.0 | 0.3277 | 0.4533 | 0.3084 | 0.3846 | [0.1771, 0.6448] | 0.375 | 1.0 | 8 | 0.4462 |
| protocol_b_holdout_021mil_n0 | dummy_most_frequent | — | 0.1144 | 0.3209 | 0.25 | 0.1215 | 0.3077 | [0.1268, 0.5763] | 0.1176 | 0.0 | 9 | 0.0006 |
| protocol_b_holdout_021mil_n0 | random_forest | 0.9892 | 1.0 | 0.5785 | 0.5948 | 0.5431 | 0.6154 | [0.3552, 0.8229] | 0.5985 | 1.0 | 5 | 12.8832 |
| protocol_b_holdout_021mil_n0 | svm_rbf | 0.9932 | 0.9992 | 0.3168 | 0.2473 | 0.1488 | 0.3077 | [0.1268, 0.5763] | 0.125 | 0.0 | 9 | 0.6043 |
| protocol_b_holdout_021mil_n1 | dummy_most_frequent | — | 0.1161 | 0.3085 | 0.25 | 0.1179 | 0.3077 | [0.1268, 0.5763] | 0.1176 | 0.0 | 9 | 0.0006 |
| protocol_b_holdout_021mil_n1 | random_forest | 0.9428 | 1.0 | 0.6222 | 0.6927 | 0.608 | 0.6154 | [0.3552, 0.8229] | 0.6042 | 1.0 | 5 | 13.1389 |
| protocol_b_holdout_021mil_n1 | svm_rbf | 0.903 | 0.9992 | 0.381 | 0.4973 | 0.4018 | 0.3846 | [0.1771, 0.6448] | 0.375 | 1.0 | 8 | 0.595 |
| protocol_b_holdout_021mil_n2 | dummy_most_frequent | — | 0.1161 | 0.3085 | 0.25 | 0.1179 | 0.3077 | [0.1268, 0.5763] | 0.1176 | 0.0 | 9 | 0.0006 |
| protocol_b_holdout_021mil_n2 | random_forest | 0.9779 | 1.0 | 0.6183 | 0.6895 | 0.6066 | 0.6154 | [0.3552, 0.8229] | 0.5985 | 1.0 | 5 | 12.843 |
| protocol_b_holdout_021mil_n2 | svm_rbf | 0.9021 | 0.9992 | 0.3817 | 0.4978 | 0.402 | 0.3846 | [0.1771, 0.6448] | 0.375 | 1.0 | 8 | 0.6085 |
| protocol_b_holdout_021mil_n3 | dummy_most_frequent | — | 0.1161 | 0.3085 | 0.25 | 0.1179 | 0.3077 | [0.1268, 0.5763] | 0.1176 | 0.0 | 9 | 0.0006 |
| protocol_b_holdout_021mil_n3 | random_forest | 0.9786 | 1.0 | 0.6248 | 0.6948 | 0.6106 | 0.6154 | [0.3552, 0.8229] | 0.6042 | 1.0 | 5 | 12.9643 |
| protocol_b_holdout_021mil_n3 | svm_rbf | 0.9182 | 0.9992 | 0.3824 | 0.4984 | 0.4023 | 0.3846 | [0.1771, 0.6448] | 0.375 | 1.0 | 8 | 0.5872 |
| protocol_c_naive_random_leaky | dummy_most_frequent | — | 0.1167 | 0.304 | 0.25 | 0.1166 | 0.3 | [0.1807, 0.4543] | 0.1154 | 0.0 | 28 | 0.0007 |
| protocol_c_naive_random_leaky | random_forest | 0.9979 | 1.0 | 0.9983 | 0.9986 | 0.9986 | 1.0 | [0.9124, 1.0] | 1.0 | 1.0 | 0 | 15.8764 |
| protocol_c_naive_random_leaky | svm_rbf | 0.9995 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | [0.9124, 1.0] | 1.0 | 1.0 | 0 | 0.8048 |

## 4. Unseen Fault-Size (Protocol B LOFSO) Summary Across All Folds

| model_name | folds | win_f1_mean | win_f1_std | win_f1_min | win_f1_max | win_bal_mean | rec_f1_mean | normal_rec_recall_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dummy_most_frequent | 12 | 0.1186 | 0.0016 | 0.1174 | 0.1215 | 0.25 | 0.1176 | 0.0 |
| random_forest | 12 | 0.4938 | 0.1187 | 0.3438 | 0.6106 | 0.5691 | 0.5014 | 1.0 |
| svm_rbf | 12 | 0.4667 | 0.2628 | 0.1406 | 0.828 | 0.55 | 0.4634 | 0.75 |

## 5. Additional Diagnostic Experiments

### ntn_028_cross_hardware_transfer
```json
{
  "note": "Cross-hardware transfer test: trained on SKF 0.007\"\u20130.021\" (depth 0.011\"), tested on NTN 0.028\" (depth 0.050\", IR & Ball only; no OR exists).",
  "recordings": [
    "B028_0",
    "B028_1",
    "B028_2",
    "B028_3",
    "IR028_0",
    "IR028_1",
    "IR028_2",
    "IR028_3"
  ],
  "windows": 934,
  "models": {
    "random_forest": {
      "window_accuracy": 0.0,
      "per_class": {
        "Ball": {
          "accuracy": 0.0,
          "correct_windows": 0,
          "total_windows": 467,
          "predicted_distribution": {
            "OuterRace": 467
          }
        },
        "InnerRace": {
          "accuracy": 0.0,
          "correct_windows": 0,
          "total_windows": 467,
          "predicted_distribution": {
            "OuterRace": 467
          }
        }
      }
    },
    "svm_rbf": {
      "window_accuracy": 0.0,
      "per_class": {
        "Ball": {
          "accuracy": 0.0,
          "correct_windows": 0,
          "total_windows": 467,
          "predicted_distribution": {
            "OuterRace": 467
          }
        },
        "InnerRace": {
          "accuracy": 0.0,
          "correct_windows": 0,
          "total_windows": 467,
          "predicted_distribution": {
            "OuterRace": 467
          }
        }
      }
    }
  }
}
```

### off_center_outer_race_transfer
```json
{
  "random_forest": {
    "@3:00": {
      "windows": 941,
      "outer_race_recall": 0.0,
      "predicted_distribution": {
        "Ball": 471,
        "InnerRace": 470
      }
    },
    "@12:00": {
      "windows": 942,
      "outer_race_recall": 0.2325,
      "predicted_distribution": {
        "Ball": 618,
        "InnerRace": 105,
        "OuterRace": 219
      }
    }
  },
  "svm_rbf": {
    "@3:00": {
      "windows": 941,
      "outer_race_recall": 0.9926,
      "predicted_distribution": {
        "Ball": 7,
        "OuterRace": 934
      }
    },
    "@12:00": {
      "windows": 942,
      "outer_race_recall": 0.3089,
      "predicted_distribution": {
        "Ball": 472,
        "InnerRace": 179,
        "OuterRace": 291
      }
    }
  }
}
```

### protocol_a_leave_one_load_out_sensitivity
```json
[
  {
    "held_out_load_hp": 0,
    "random_forest": {
      "win_f1_macro": 0.8669,
      "rec_f1_macro": 0.9143,
      "normal_rec_recall": 1.0
    },
    "svm_rbf": {
      "win_f1_macro": 0.7268,
      "rec_f1_macro": 0.7143,
      "normal_rec_recall": 0.0
    }
  },
  {
    "held_out_load_hp": 1,
    "random_forest": {
      "win_f1_macro": 0.9993,
      "rec_f1_macro": 1.0,
      "normal_rec_recall": 1.0
    },
    "svm_rbf": {
      "win_f1_macro": 1.0,
      "rec_f1_macro": 1.0,
      "normal_rec_recall": 1.0
    }
  },
  {
    "held_out_load_hp": 2,
    "random_forest": {
      "win_f1_macro": 0.9965,
      "rec_f1_macro": 1.0,
      "normal_rec_recall": 1.0
    },
    "svm_rbf": {
      "win_f1_macro": 1.0,
      "rec_f1_macro": 1.0,
      "normal_rec_recall": 1.0
    }
  },
  {
    "held_out_load_hp": 3,
    "random_forest": {
      "win_f1_macro": 0.9019,
      "rec_f1_macro": 1.0,
      "normal_rec_recall": 1.0
    },
    "svm_rbf": {
      "win_f1_macro": 0.9199,
      "rec_f1_macro": 0.9143,
      "normal_rec_recall": 1.0
    }
  }
]
```

## 6. Misclassified Recordings (Protocols A & B)

### `protocol_a_test_load_3hp` — `svm_rbf`
- `OR014@6_3` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`3 HP`, votes=`{'Ball': 69, 'OuterRace': 49}`)

### `protocol_b_holdout_007mil_n0` — `random_forest`
- `IR007_0` (true=`InnerRace`, pred=`OuterRace`, diam=`0.007`, load=`0 HP`, votes=`{'Ball': 15, 'InnerRace': 32, 'OuterRace': 70}`)
- `IR007_1` (true=`InnerRace`, pred=`OuterRace`, diam=`0.007`, load=`1 HP`, votes=`{'Ball': 19, 'InnerRace': 8, 'OuterRace': 91}`)
- `IR007_2` (true=`InnerRace`, pred=`OuterRace`, diam=`0.007`, load=`2 HP`, votes=`{'OuterRace': 118}`)
- `IR007_3` (true=`InnerRace`, pred=`OuterRace`, diam=`0.007`, load=`3 HP`, votes=`{'OuterRace': 119}`)
- `OR007@6_0` (true=`OuterRace`, pred=`InnerRace`, diam=`0.007`, load=`0 HP`, votes=`{'Ball': 50, 'InnerRace': 68}`)
- `OR007@6_1` (true=`OuterRace`, pred=`InnerRace`, diam=`0.007`, load=`1 HP`, votes=`{'InnerRace': 118}`)
- `OR007@6_2` (true=`OuterRace`, pred=`InnerRace`, diam=`0.007`, load=`2 HP`, votes=`{'Ball': 15, 'InnerRace': 102}`)
- `OR007@6_3` (true=`OuterRace`, pred=`InnerRace`, diam=`0.007`, load=`3 HP`, votes=`{'InnerRace': 118}`)

### `protocol_b_holdout_007mil_n0` — `svm_rbf`
- `Normal_0` (true=`Normal`, pred=`OuterRace`, diam=`None`, load=`0 HP`, votes=`{'OuterRace': 58}`)

### `protocol_b_holdout_007mil_n1` — `random_forest`
- `IR007_0` (true=`InnerRace`, pred=`OuterRace`, diam=`0.007`, load=`0 HP`, votes=`{'Ball': 5, 'InnerRace': 42, 'OuterRace': 70}`)
- `IR007_1` (true=`InnerRace`, pred=`OuterRace`, diam=`0.007`, load=`1 HP`, votes=`{'Ball': 5, 'InnerRace': 19, 'OuterRace': 94}`)
- `IR007_2` (true=`InnerRace`, pred=`OuterRace`, diam=`0.007`, load=`2 HP`, votes=`{'OuterRace': 118}`)
- `IR007_3` (true=`InnerRace`, pred=`OuterRace`, diam=`0.007`, load=`3 HP`, votes=`{'OuterRace': 119}`)
- `OR007@6_1` (true=`OuterRace`, pred=`InnerRace`, diam=`0.007`, load=`1 HP`, votes=`{'InnerRace': 118}`)
- `OR007@6_2` (true=`OuterRace`, pred=`InnerRace`, diam=`0.007`, load=`2 HP`, votes=`{'Ball': 2, 'InnerRace': 115}`)
- `OR007@6_3` (true=`OuterRace`, pred=`InnerRace`, diam=`0.007`, load=`3 HP`, votes=`{'InnerRace': 118}`)

### `protocol_b_holdout_007mil_n1` — `svm_rbf`
- `IR007_1` (true=`InnerRace`, pred=`Ball`, diam=`0.007`, load=`1 HP`, votes=`{'Ball': 85, 'InnerRace': 33}`)
- `IR007_2` (true=`InnerRace`, pred=`Ball`, diam=`0.007`, load=`2 HP`, votes=`{'Ball': 79, 'InnerRace': 39}`)
- `IR007_3` (true=`InnerRace`, pred=`Ball`, diam=`0.007`, load=`3 HP`, votes=`{'Ball': 87, 'InnerRace': 32}`)

### `protocol_b_holdout_007mil_n2` — `random_forest`
- `IR007_0` (true=`InnerRace`, pred=`OuterRace`, diam=`0.007`, load=`0 HP`, votes=`{'Ball': 6, 'InnerRace': 45, 'OuterRace': 66}`)
- `IR007_1` (true=`InnerRace`, pred=`OuterRace`, diam=`0.007`, load=`1 HP`, votes=`{'Ball': 6, 'InnerRace': 22, 'OuterRace': 90}`)
- `IR007_2` (true=`InnerRace`, pred=`OuterRace`, diam=`0.007`, load=`2 HP`, votes=`{'OuterRace': 118}`)
- `IR007_3` (true=`InnerRace`, pred=`OuterRace`, diam=`0.007`, load=`3 HP`, votes=`{'OuterRace': 119}`)
- `OR007@6_1` (true=`OuterRace`, pred=`InnerRace`, diam=`0.007`, load=`1 HP`, votes=`{'InnerRace': 118}`)
- `OR007@6_2` (true=`OuterRace`, pred=`Ball`, diam=`0.007`, load=`2 HP`, votes=`{'Ball': 70, 'InnerRace': 45, 'OuterRace': 2}`)
- `OR007@6_3` (true=`OuterRace`, pred=`InnerRace`, diam=`0.007`, load=`3 HP`, votes=`{'Ball': 12, 'InnerRace': 104, 'OuterRace': 2}`)

### `protocol_b_holdout_007mil_n2` — `svm_rbf`
- `IR007_1` (true=`InnerRace`, pred=`Ball`, diam=`0.007`, load=`1 HP`, votes=`{'Ball': 84, 'InnerRace': 34}`)
- `IR007_2` (true=`InnerRace`, pred=`Ball`, diam=`0.007`, load=`2 HP`, votes=`{'Ball': 79, 'InnerRace': 39}`)
- `IR007_3` (true=`InnerRace`, pred=`Ball`, diam=`0.007`, load=`3 HP`, votes=`{'Ball': 86, 'InnerRace': 33}`)

### `protocol_b_holdout_007mil_n3` — `random_forest`
- `IR007_0` (true=`InnerRace`, pred=`OuterRace`, diam=`0.007`, load=`0 HP`, votes=`{'Ball': 7, 'InnerRace': 42, 'OuterRace': 68}`)
- `IR007_1` (true=`InnerRace`, pred=`OuterRace`, diam=`0.007`, load=`1 HP`, votes=`{'Ball': 6, 'InnerRace': 19, 'OuterRace': 93}`)
- `IR007_2` (true=`InnerRace`, pred=`OuterRace`, diam=`0.007`, load=`2 HP`, votes=`{'OuterRace': 118}`)
- `IR007_3` (true=`InnerRace`, pred=`OuterRace`, diam=`0.007`, load=`3 HP`, votes=`{'OuterRace': 119}`)
- `OR007@6_1` (true=`OuterRace`, pred=`InnerRace`, diam=`0.007`, load=`1 HP`, votes=`{'InnerRace': 118}`)
- `OR007@6_2` (true=`OuterRace`, pred=`Ball`, diam=`0.007`, load=`2 HP`, votes=`{'Ball': 75, 'InnerRace': 42}`)
- `OR007@6_3` (true=`OuterRace`, pred=`InnerRace`, diam=`0.007`, load=`3 HP`, votes=`{'Ball': 14, 'InnerRace': 104}`)

### `protocol_b_holdout_007mil_n3` — `svm_rbf`
- `IR007_1` (true=`InnerRace`, pred=`Ball`, diam=`0.007`, load=`1 HP`, votes=`{'Ball': 82, 'InnerRace': 36}`)
- `IR007_2` (true=`InnerRace`, pred=`Ball`, diam=`0.007`, load=`2 HP`, votes=`{'Ball': 77, 'InnerRace': 41}`)
- `IR007_3` (true=`InnerRace`, pred=`Ball`, diam=`0.007`, load=`3 HP`, votes=`{'Ball': 84, 'InnerRace': 35}`)

### `protocol_b_holdout_014mil_n0` — `random_forest`
- `IR014_0` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`0 HP`, votes=`{'Ball': 117}`)
- `IR014_1` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`1 HP`, votes=`{'Ball': 117}`)
- `IR014_2` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`2 HP`, votes=`{'Ball': 117}`)
- `IR014_3` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`3 HP`, votes=`{'Ball': 117}`)
- `OR014@6_0` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`0 HP`, votes=`{'Ball': 117}`)
- `OR014@6_1` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`1 HP`, votes=`{'Ball': 118}`)
- `OR014@6_2` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`2 HP`, votes=`{'Ball': 117}`)
- `OR014@6_3` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`3 HP`, votes=`{'Ball': 118}`)

### `protocol_b_holdout_014mil_n0` — `svm_rbf`
- `IR014_0` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`0 HP`, votes=`{'Ball': 62, 'OuterRace': 55}`)
- `IR014_1` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`1 HP`, votes=`{'Ball': 107, 'OuterRace': 10}`)
- `IR014_2` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`2 HP`, votes=`{'Ball': 108, 'OuterRace': 9}`)
- `IR014_3` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`3 HP`, votes=`{'Ball': 110, 'OuterRace': 7}`)
- `Normal_0` (true=`Normal`, pred=`Ball`, diam=`None`, load=`0 HP`, votes=`{'Ball': 49, 'Normal': 9}`)
- `OR014@6_0` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`0 HP`, votes=`{'Ball': 117}`)
- `OR014@6_1` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`1 HP`, votes=`{'Ball': 118}`)
- `OR014@6_2` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`2 HP`, votes=`{'Ball': 117}`)
- `OR014@6_3` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`3 HP`, votes=`{'Ball': 118}`)

### `protocol_b_holdout_014mil_n1` — `random_forest`
- `IR014_0` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`0 HP`, votes=`{'Ball': 117}`)
- `IR014_1` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`1 HP`, votes=`{'Ball': 117}`)
- `IR014_2` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`2 HP`, votes=`{'Ball': 117}`)
- `IR014_3` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`3 HP`, votes=`{'Ball': 117}`)
- `OR014@6_0` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`0 HP`, votes=`{'Ball': 117}`)
- `OR014@6_1` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`1 HP`, votes=`{'Ball': 117, 'Normal': 1}`)
- `OR014@6_2` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`2 HP`, votes=`{'Ball': 117}`)
- `OR014@6_3` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`3 HP`, votes=`{'Ball': 110, 'Normal': 8}`)

### `protocol_b_holdout_014mil_n1` — `svm_rbf`
- `IR014_0` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`0 HP`, votes=`{'Ball': 79, 'OuterRace': 38}`)
- `IR014_1` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`1 HP`, votes=`{'Ball': 108, 'OuterRace': 9}`)
- `IR014_2` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`2 HP`, votes=`{'Ball': 112, 'OuterRace': 5}`)
- `IR014_3` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`3 HP`, votes=`{'Ball': 110, 'OuterRace': 7}`)
- `OR014@6_0` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`0 HP`, votes=`{'Ball': 117}`)
- `OR014@6_1` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`1 HP`, votes=`{'Ball': 118}`)
- `OR014@6_2` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`2 HP`, votes=`{'Ball': 117}`)
- `OR014@6_3` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`3 HP`, votes=`{'Ball': 118}`)

### `protocol_b_holdout_014mil_n2` — `random_forest`
- `IR014_0` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`0 HP`, votes=`{'Ball': 117}`)
- `IR014_1` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`1 HP`, votes=`{'Ball': 117}`)
- `IR014_2` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`2 HP`, votes=`{'Ball': 117}`)
- `IR014_3` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`3 HP`, votes=`{'Ball': 117}`)
- `OR014@6_0` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`0 HP`, votes=`{'Ball': 117}`)
- `OR014@6_1` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`1 HP`, votes=`{'Ball': 117, 'Normal': 1}`)
- `OR014@6_2` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`2 HP`, votes=`{'Ball': 117}`)
- `OR014@6_3` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`3 HP`, votes=`{'Ball': 108, 'Normal': 10}`)

### `protocol_b_holdout_014mil_n2` — `svm_rbf`
- `IR014_0` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`0 HP`, votes=`{'Ball': 83, 'OuterRace': 34}`)
- `IR014_1` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`1 HP`, votes=`{'Ball': 108, 'OuterRace': 9}`)
- `IR014_2` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`2 HP`, votes=`{'Ball': 112, 'OuterRace': 5}`)
- `IR014_3` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`3 HP`, votes=`{'Ball': 111, 'OuterRace': 6}`)
- `OR014@6_0` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`0 HP`, votes=`{'Ball': 117}`)
- `OR014@6_1` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`1 HP`, votes=`{'Ball': 118}`)
- `OR014@6_2` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`2 HP`, votes=`{'Ball': 117}`)
- `OR014@6_3` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`3 HP`, votes=`{'Ball': 118}`)

### `protocol_b_holdout_014mil_n3` — `random_forest`
- `IR014_0` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`0 HP`, votes=`{'Ball': 117}`)
- `IR014_1` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`1 HP`, votes=`{'Ball': 117}`)
- `IR014_2` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`2 HP`, votes=`{'Ball': 117}`)
- `IR014_3` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`3 HP`, votes=`{'Ball': 117}`)
- `OR014@6_0` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`0 HP`, votes=`{'Ball': 117}`)
- `OR014@6_1` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`1 HP`, votes=`{'Ball': 117, 'Normal': 1}`)
- `OR014@6_2` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`2 HP`, votes=`{'Ball': 117}`)
- `OR014@6_3` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`3 HP`, votes=`{'Ball': 108, 'Normal': 10}`)

### `protocol_b_holdout_014mil_n3` — `svm_rbf`
- `IR014_0` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`0 HP`, votes=`{'Ball': 84, 'OuterRace': 33}`)
- `IR014_1` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`1 HP`, votes=`{'Ball': 108, 'OuterRace': 9}`)
- `IR014_2` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`2 HP`, votes=`{'Ball': 113, 'OuterRace': 4}`)
- `IR014_3` (true=`InnerRace`, pred=`Ball`, diam=`0.014`, load=`3 HP`, votes=`{'Ball': 111, 'OuterRace': 6}`)
- `OR014@6_0` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`0 HP`, votes=`{'Ball': 117}`)
- `OR014@6_1` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`1 HP`, votes=`{'Ball': 118}`)
- `OR014@6_2` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`2 HP`, votes=`{'Ball': 117}`)
- `OR014@6_3` (true=`OuterRace`, pred=`Ball`, diam=`0.014`, load=`3 HP`, votes=`{'Ball': 118}`)

### `protocol_b_holdout_021mil_n0` — `random_forest`
- `B021_2` (true=`Ball`, pred=`OuterRace`, diam=`0.021`, load=`2 HP`, votes=`{'Ball': 31, 'OuterRace': 87}`)
- `IR021_0` (true=`InnerRace`, pred=`OuterRace`, diam=`0.021`, load=`0 HP`, votes=`{'OuterRace': 118}`)
- `IR021_1` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`1 HP`, votes=`{'Ball': 87, 'OuterRace': 30}`)
- `IR021_2` (true=`InnerRace`, pred=`OuterRace`, diam=`0.021`, load=`2 HP`, votes=`{'Ball': 2, 'OuterRace': 115}`)
- `IR021_3` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`3 HP`, votes=`{'Ball': 59, 'OuterRace': 59}`)

### `protocol_b_holdout_021mil_n0` — `svm_rbf`
- `IR021_0` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`0 HP`, votes=`{'Ball': 118}`)
- `IR021_1` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`1 HP`, votes=`{'Ball': 117}`)
- `IR021_2` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`2 HP`, votes=`{'Ball': 117}`)
- `IR021_3` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`3 HP`, votes=`{'Ball': 118}`)
- `Normal_0` (true=`Normal`, pred=`OuterRace`, diam=`None`, load=`0 HP`, votes=`{'OuterRace': 58}`)
- `OR021@6_0` (true=`OuterRace`, pred=`Ball`, diam=`0.021`, load=`0 HP`, votes=`{'Ball': 118}`)
- `OR021@6_1` (true=`OuterRace`, pred=`Ball`, diam=`0.021`, load=`1 HP`, votes=`{'Ball': 110, 'InnerRace': 3, 'OuterRace': 5}`)
- `OR021@6_2` (true=`OuterRace`, pred=`Ball`, diam=`0.021`, load=`2 HP`, votes=`{'Ball': 108, 'InnerRace': 3, 'OuterRace': 7}`)
- `OR021@6_3` (true=`OuterRace`, pred=`Ball`, diam=`0.021`, load=`3 HP`, votes=`{'Ball': 84, 'InnerRace': 12, 'OuterRace': 22}`)

### `protocol_b_holdout_021mil_n1` — `random_forest`
- `B021_2` (true=`Ball`, pred=`OuterRace`, diam=`0.021`, load=`2 HP`, votes=`{'Ball': 47, 'OuterRace': 71}`)
- `IR021_0` (true=`InnerRace`, pred=`OuterRace`, diam=`0.021`, load=`0 HP`, votes=`{'OuterRace': 118}`)
- `IR021_1` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`1 HP`, votes=`{'Ball': 79, 'OuterRace': 38}`)
- `IR021_2` (true=`InnerRace`, pred=`OuterRace`, diam=`0.021`, load=`2 HP`, votes=`{'Ball': 2, 'OuterRace': 115}`)
- `IR021_3` (true=`InnerRace`, pred=`OuterRace`, diam=`0.021`, load=`3 HP`, votes=`{'Ball': 57, 'OuterRace': 61}`)

### `protocol_b_holdout_021mil_n1` — `svm_rbf`
- `IR021_0` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`0 HP`, votes=`{'Ball': 118}`)
- `IR021_1` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`1 HP`, votes=`{'Ball': 117}`)
- `IR021_2` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`2 HP`, votes=`{'Ball': 117}`)
- `IR021_3` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`3 HP`, votes=`{'Ball': 118}`)
- `OR021@6_0` (true=`OuterRace`, pred=`Ball`, diam=`0.021`, load=`0 HP`, votes=`{'Ball': 118}`)
- `OR021@6_1` (true=`OuterRace`, pred=`Ball`, diam=`0.021`, load=`1 HP`, votes=`{'Ball': 110, 'InnerRace': 3, 'OuterRace': 5}`)
- `OR021@6_2` (true=`OuterRace`, pred=`Ball`, diam=`0.021`, load=`2 HP`, votes=`{'Ball': 108, 'InnerRace': 3, 'OuterRace': 7}`)
- `OR021@6_3` (true=`OuterRace`, pred=`Ball`, diam=`0.021`, load=`3 HP`, votes=`{'Ball': 84, 'InnerRace': 12, 'OuterRace': 22}`)

### `protocol_b_holdout_021mil_n2` — `random_forest`
- `B021_2` (true=`Ball`, pred=`OuterRace`, diam=`0.021`, load=`2 HP`, votes=`{'Ball': 48, 'OuterRace': 70}`)
- `IR021_0` (true=`InnerRace`, pred=`OuterRace`, diam=`0.021`, load=`0 HP`, votes=`{'OuterRace': 118}`)
- `IR021_1` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`1 HP`, votes=`{'Ball': 85, 'OuterRace': 32}`)
- `IR021_2` (true=`InnerRace`, pred=`OuterRace`, diam=`0.021`, load=`2 HP`, votes=`{'Ball': 2, 'OuterRace': 115}`)
- `IR021_3` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`3 HP`, votes=`{'Ball': 60, 'OuterRace': 58}`)

### `protocol_b_holdout_021mil_n2` — `svm_rbf`
- `IR021_0` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`0 HP`, votes=`{'Ball': 118}`)
- `IR021_1` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`1 HP`, votes=`{'Ball': 117}`)
- `IR021_2` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`2 HP`, votes=`{'Ball': 117}`)
- `IR021_3` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`3 HP`, votes=`{'Ball': 118}`)
- `OR021@6_0` (true=`OuterRace`, pred=`Ball`, diam=`0.021`, load=`0 HP`, votes=`{'Ball': 118}`)
- `OR021@6_1` (true=`OuterRace`, pred=`Ball`, diam=`0.021`, load=`1 HP`, votes=`{'Ball': 110, 'InnerRace': 3, 'OuterRace': 5}`)
- `OR021@6_2` (true=`OuterRace`, pred=`Ball`, diam=`0.021`, load=`2 HP`, votes=`{'Ball': 108, 'InnerRace': 3, 'OuterRace': 7}`)
- `OR021@6_3` (true=`OuterRace`, pred=`Ball`, diam=`0.021`, load=`3 HP`, votes=`{'Ball': 84, 'InnerRace': 12, 'OuterRace': 22}`)

### `protocol_b_holdout_021mil_n3` — `random_forest`
- `B021_2` (true=`Ball`, pred=`OuterRace`, diam=`0.021`, load=`2 HP`, votes=`{'Ball': 52, 'OuterRace': 66}`)
- `IR021_0` (true=`InnerRace`, pred=`OuterRace`, diam=`0.021`, load=`0 HP`, votes=`{'OuterRace': 118}`)
- `IR021_1` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`1 HP`, votes=`{'Ball': 80, 'OuterRace': 37}`)
- `IR021_2` (true=`InnerRace`, pred=`OuterRace`, diam=`0.021`, load=`2 HP`, votes=`{'Ball': 2, 'OuterRace': 115}`)
- `IR021_3` (true=`InnerRace`, pred=`OuterRace`, diam=`0.021`, load=`3 HP`, votes=`{'Ball': 58, 'OuterRace': 60}`)

### `protocol_b_holdout_021mil_n3` — `svm_rbf`
- `IR021_0` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`0 HP`, votes=`{'Ball': 118}`)
- `IR021_1` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`1 HP`, votes=`{'Ball': 117}`)
- `IR021_2` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`2 HP`, votes=`{'Ball': 117}`)
- `IR021_3` (true=`InnerRace`, pred=`Ball`, diam=`0.021`, load=`3 HP`, votes=`{'Ball': 118}`)
- `OR021@6_0` (true=`OuterRace`, pred=`Ball`, diam=`0.021`, load=`0 HP`, votes=`{'Ball': 118}`)
- `OR021@6_1` (true=`OuterRace`, pred=`Ball`, diam=`0.021`, load=`1 HP`, votes=`{'Ball': 110, 'InnerRace': 3, 'OuterRace': 5}`)
- `OR021@6_2` (true=`OuterRace`, pred=`Ball`, diam=`0.021`, load=`2 HP`, votes=`{'Ball': 108, 'InnerRace': 3, 'OuterRace': 7}`)
- `OR021@6_3` (true=`OuterRace`, pred=`Ball`, diam=`0.021`, load=`3 HP`, votes=`{'Ball': 84, 'InnerRace': 12, 'OuterRace': 22}`)

## 7. Key Limitations
- All recordings come from a single CWRU laboratory test rig; laboratory accuracy does not prove industrial deployment reliability.
- Only 4 Normal baseline `.mat` files exist (one per load 0–3 HP), so each held-out Normal test set contains only 1 recording.
- Outer-race off-center files (`@3:00`, `@12:00`) are absent for `0.014"`, so the primary balanced subset uses centered `@6:00` outer-race recordings.
- `0.028"` recordings use NTN equivalent bearings (0.050" depth) rather than SKF (0.011" depth) and lack Outer Race faults.
