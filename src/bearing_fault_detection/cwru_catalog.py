"""Verified catalog of official Case Western Reserve University (CWRU) bearing recordings.

File IDs, motor loads, approximate speeds, fault diameters, outer-race positions, and
bearing manufacturers were verified directly against the official CWRU Bearing Data Center
webpages:
  - https://engineering.case.edu/bearingdatacenter/normal-baseline-data
  - https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data
  - https://engineering.case.edu/bearingdatacenter/fault-specifications
  - https://engineering.case.edu/bearingdatacenter/bearing-information
"""

from __future__ import annotations

from dataclasses import dataclass

BASE_URL = "https://engineering.case.edu/sites/default/files"

LOAD_TO_APPROX_RPM: dict[int, int] = {
    0: 1797,
    1: 1772,
    2: 1750,
    3: 1730,
}

# Official SKF 6205-2RS JEM Drive-End defect frequency multipliers (multiple of shaft Hz).
SKF_6205_DEFECT_MULTIPLIERS: dict[str, float] = {
    "BPFI": 5.4152,
    "BPFO": 3.5848,
    "FTF": 0.39828,
    "2xBSF": 4.7135,
}


@dataclass(frozen=True)
class CatalogEntry:
    """Single official CWRU MATLAB recording descriptor."""

    recording_id: str
    filename: str
    url: str
    condition: str
    fault_type: str
    fault_diameter_in: float | None
    fault_depth_in: float | None
    motor_load_hp: int
    approx_rpm: int
    documented_sampling_rate_hz: int
    sensor_subset: str
    outer_race_pos: str | None
    bearing_make: str
    primary_subset: bool
    notes: str = ""


def _entry(
    file_num: int,
    recording_id: str,
    condition: str,
    fault_type: str,
    fault_diameter_in: float | None,
    fault_depth_in: float | None,
    motor_load_hp: int,
    documented_sampling_rate_hz: int,
    sensor_subset: str,
    outer_race_pos: str | None,
    bearing_make: str,
    primary_subset: bool,
    notes: str = "",
) -> CatalogEntry:
    filename = f"{file_num}.mat"
    return CatalogEntry(
        recording_id=recording_id,
        filename=filename,
        url=f"{BASE_URL}/{filename}",
        condition=condition,
        fault_type=fault_type,
        fault_diameter_in=fault_diameter_in,
        fault_depth_in=fault_depth_in,
        motor_load_hp=motor_load_hp,
        approx_rpm=LOAD_TO_APPROX_RPM[motor_load_hp],
        documented_sampling_rate_hz=documented_sampling_rate_hz,
        sensor_subset=sensor_subset,
        outer_race_pos=outer_race_pos,
        bearing_make=bearing_make,
        primary_subset=primary_subset,
        notes=notes,
    )


def build_cwru_catalog(
    *,
    normal_fs_hz: int = 48000,
    fault_fs_hz: int = 12000,
    include_off_center_outer_race: bool = False,
    include_ntn_028: bool = True,
) -> list[CatalogEntry]:
    """Return the official CWRU catalog covering Normal baseline + 12 kHz DE faults.

    Primary balanced SKF subset (40 recordings):
      - 4 Normal baseline recordings (loads 0-3 HP)
      - 12 Inner Race SKF recordings (0.007", 0.014", 0.021" x 4 loads)
      - 12 Ball SKF recordings (0.007", 0.014", 0.021" x 4 loads)
      - 12 Outer Race centered @6:00 SKF recordings (0.007", 0.014", 0.021" x 4 loads)

    Additional documented recordings:
      - 16 Outer Race off-center (@3:00 and @12:00) SKF recordings (only exist for 0.007" and 0.021")
      - 8 NTN 0.028" recordings (IR and Ball only; different bearing manufacturer & depth 0.050")
    """
    entries: list[CatalogEntry] = []

    # Normal baseline (97-100.mat)
    for load_hp, file_num in [(0, 97), (1, 98), (2, 99), (3, 100)]:
        entries.append(
            _entry(
                file_num=file_num,
                recording_id=f"Normal_{load_hp}",
                condition="Normal",
                fault_type="Normal",
                fault_diameter_in=None,
                fault_depth_in=None,
                motor_load_hp=load_hp,
                documented_sampling_rate_hz=normal_fs_hz,
                sensor_subset="Normal_Baseline",
                outer_race_pos=None,
                bearing_make="SKF",
                primary_subset=True,
                notes="Healthy baseline; verify sampling rate against sample count.",
            )
        )

    # SKF 0.007", 0.014", 0.021" Drive-End 12 kHz faults
    skf_table: list[tuple[float, str, str | None, list[int], bool, str]] = [
        # 0.007" (depth 0.011")
        (0.007, "InnerRace", None, [105, 106, 107, 108], True, ""),
        (0.007, "Ball", None, [118, 119, 120, 121], True, ""),
        (0.007, "OuterRace", "@6:00", [130, 131, 132, 133], True, "Centered @6:00 per CWRU table."),
        (
            0.007,
            "OuterRace",
            "@3:00",
            [144, 145, 146, 147],
            include_off_center_outer_race,
            "Off-center @3:00; unavailable for 0.014\".",
        ),
        (
            0.007,
            "OuterRace",
            "@12:00",
            [156, 158, 159, 160],
            include_off_center_outer_race,
            "Off-center @12:00 (157.mat absent on CWRU table); unavailable for 0.014\".",
        ),
        # 0.014" (depth 0.011")
        (0.014, "InnerRace", None, [169, 170, 171, 172], True, ""),
        (0.014, "Ball", None, [185, 186, 187, 188], True, ""),
        (0.014, "OuterRace", "@6:00", [197, 198, 199, 200], True, "Centered @6:00 per CWRU table."),
        # 0.021" (depth 0.011")
        (0.021, "InnerRace", None, [209, 210, 211, 212], True, ""),
        (0.021, "Ball", None, [222, 223, 224, 225], True, ""),
        (0.021, "OuterRace", "@6:00", [234, 235, 236, 237], True, "Centered @6:00 per CWRU table."),
        (
            0.021,
            "OuterRace",
            "@3:00",
            [246, 247, 248, 249],
            include_off_center_outer_race,
            "Off-center @3:00; unavailable for 0.014\".",
        ),
        (
            0.021,
            "OuterRace",
            "@12:00",
            [258, 259, 260, 261],
            include_off_center_outer_race,
            "Off-center @12:00; unavailable for 0.014\".",
        ),
    ]

    for diam, ftype, pos, file_nums, is_primary, note in skf_table:
        diam_mil = int(round(diam * 1000))
        short = {"InnerRace": "IR", "Ball": "B", "OuterRace": "OR"}[ftype]
        pos_tag = pos.replace(":00", "") if pos else ""
        for load_hp, file_num in enumerate(file_nums):
            rec_id = f"{short}{diam_mil:03d}{pos_tag}_{load_hp}"
            entries.append(
                _entry(
                    file_num=file_num,
                    recording_id=rec_id,
                    condition="Faulty",
                    fault_type=ftype,
                    fault_diameter_in=diam,
                    fault_depth_in=0.011,
                    motor_load_hp=load_hp,
                    documented_sampling_rate_hz=fault_fs_hz,
                    sensor_subset="12k_DE_Fault",
                    outer_race_pos=pos,
                    bearing_make="SKF",
                    primary_subset=is_primary,
                    notes=note,
                )
            )

    # Optional NTN 0.028" (depth 0.050") — kept primary_subset=False for clean SKF LOFSO
    if include_ntn_028:
        ntn_table = [
            ("InnerRace", [3001, 3002, 3003, 3004]),
            ("Ball", [3005, 3006, 3007, 3008]),
        ]
        for ftype, file_nums in ntn_table:
            short = "IR" if ftype == "InnerRace" else "B"
            for load_hp, file_num in enumerate(file_nums):
                entries.append(
                    _entry(
                        file_num=file_num,
                        recording_id=f"{short}028_{load_hp}",
                        condition="Faulty",
                        fault_type=ftype,
                        fault_diameter_in=0.028,
                        fault_depth_in=0.050,
                        motor_load_hp=load_hp,
                        documented_sampling_rate_hz=fault_fs_hz,
                        sensor_subset="12k_DE_Fault_NTN",
                        outer_race_pos=None,
                        bearing_make="NTN",
                        primary_subset=False,
                        notes="NTN equivalent bearing (depth 0.050\"), excluded from primary SKF splits.",
                    )
                )

    return entries
