"""Write the HCP/IBC contrast registry used by the external benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.benchmark.schemas import ContrastRegistryEntry

# (contrast_id, query_text, hcp filename, ibc task or None, ibc contrast definition or None, fig4)
REGISTRY_SPEC: list[tuple[str, str, str, str | None, str | None, bool]] = [
    ("EMOTION_FACES_SHAPES", "Emotional face comparison vs shape comparison", "tfMRI_EMOTION_FACES_minus_SHAPES_zstat1.nii.gz", "hcp_emotion", "Emotional face comparison vs shape comparison", False),
    ("EMOTION_FACES", "Emotional face comparison", "tfMRI_EMOTION_FACES_zstat1.nii.gz", "hcp_emotion", "Emotional face comparison", False),
    ("EMOTION_SHAPES", "Shape comparison", "tfMRI_EMOTION_SHAPES_zstat1.nii.gz", "hcp_emotion", "Shape comparison", False),
    ("GAMBLING_PUNISH", "negative gambling outcome", "tfMRI_GAMBLING_PUNISH_zstat1.nii.gz", "hcp_gambling", "negative gambling outcome", False),
    ("GAMBLING_REWARD_PUNISH", "positive versus Negative gambling outcome", "tfMRI_GAMBLING_REWARD_minus_PUNISH_zstat1.nii.gz", "hcp_gambling", "positive versus Negative gambling outcome", False),
    ("GAMBLING_REWARD", "Gambling with positive outcome", "tfMRI_GAMBLING_REWARD_zstat1.nii.gz", "hcp_gambling", "Gambling with positive outcome", False),
    ("LANGUAGE_MATH", "Mental additions", "tfMRI_LANGUAGE_MATH_zstat1.nii.gz", "hcp_language", "Mental additions", False),
    ("LANGUAGE_STORY_MATH", "Listening to story vs mental additions", "tfMRI_LANGUAGE_STORY_minus_MATH_zstat1.nii.gz", "hcp_language", "Listening to story vs mental additions", False),
    ("LANGUAGE_STORY", "Listening to story", "tfMRI_LANGUAGE_STORY_zstat1.nii.gz", "hcp_language", "Listening to story", False),
    ("MOTOR_AVERAGE", "Average motor movement", "tfMRI_MOTOR_AVG_zstat1.nii.gz", None, None, False),
    ("MOTOR_CUE_AVERAGE", "Motion cue versus average movement", "tfMRI_MOTOR_CUE_AVG_zstat1.nii.gz", None, None, False),
    ("MOTOR_CUE", "Motion cue of motion", "tfMRI_MOTOR_CUE_zstat1.nii.gz", "hcp_motor", "Motion cue of motion", False),
    ("MOTOR_LEFT_FOOT_AVERAGE", "Move left foot vs right foot, hands and tongue", "tfMRI_MOTOR_LEFT_FOOT_minus_AVG_zstat1.nii.gz", "hcp_motor", "Move left foot vs right foot, hands and tongue", False),
    ("MOTOR_LEFT_FOOT", "Move left foot", "tfMRI_MOTOR_LEFT_FOOT_zstat1.nii.gz", "hcp_motor", "Move left foot", False),
    ("MOTOR_LEFT_HAND_AVERAGE", "Move left hand vs right hand, feet and tongue", "tfMRI_MOTOR_LEFT_HAND_minus_AVG_zstat1.nii.gz", "hcp_motor", "Move left hand vs right hand, feet and tongue", False),
    ("MOTOR_LEFT_HAND", "Move left hand", "tfMRI_MOTOR_LEFT_HAND_zstat1.nii.gz", "hcp_motor", "Move left hand", False),
    ("MOTOR_RIGHT_FOOT_AVERAGE", "Move right foot vs left foot, hands and tongue", "tfMRI_MOTOR_RIGHT_FOOT_minus_AVG_zstat1.nii.gz", "hcp_motor", "Move right foot vs left foot, hands and tongue", False),
    ("MOTOR_RIGHT_FOOT", "Move right foot", "tfMRI_MOTOR_RIGHT_FOOT_zstat1.nii.gz", "hcp_motor", "Move right foot", False),
    ("MOTOR_RIGHT_HAND_AVERAGE", "Move right hand vs left hand, feet and tongue", "tfMRI_MOTOR_RIGHT_HAND_minus_AVG_zstat1.nii.gz", "hcp_motor", "Move right hand vs left hand, feet and tongue", False),
    ("MOTOR_RIGHT_HAND", "Move right hand", "tfMRI_MOTOR_RIGHT_HAND_zstat1.nii.gz", "hcp_motor", "Move right hand", False),
    ("MOTOR_TONGUE_AVERAGE", "Move tongue vs hands and feet", "tfMRI_MOTOR_TONGUE_minus_AVG_zstat1.nii.gz", "hcp_motor", "Move tongue vs hands and feet", False),
    ("MOTOR_TONGUE", "Move tongue", "tfMRI_MOTOR_TONGUE_zstat1.nii.gz", "hcp_motor", "Move tongue", True),
    ("RELATIONAL_MATCH_REL", "Visual feature matching vs relational comparison", "tfMRI_RELATIONAL_MATCH_minus_REL_zstat1.nii.gz", None, None, False),
    ("RELATIONAL_MATCH", "Visual feature matching vs fixation", "tfMRI_RELATIONAL_MATCH_zstat1.nii.gz", "hcp_relational", "Visual feature matching vs fixation", False),
    ("RELATIONAL_REL", "Relational comparison vs fixation", "tfMRI_RELATIONAL_REL_zstat1.nii.gz", "hcp_relational", "Relational comparison vs fixation", False),
    ("SOCIAL_RANDOM", "Random motion vs fixation", "tfMRI_SOCIAL_RANDOM_zstat1.nii.gz", "hcp_social", "Random motion vs fixation", False),
    ("SOCIAL_TOM_RANDOM", "Mental motion vs random motion", "tfMRI_SOCIAL_TOM_minus_RANDOM_zstat1.nii.gz", "hcp_social", "Mental motion vs random motion", True),
    ("SOCIAL_TOM", "Mental motion vs fixation", "tfMRI_SOCIAL_TOM_zstat1.nii.gz", "hcp_social", "Mental motion vs fixation", False),
    ("WM_0BK_BODY", "Body image 0-back task vs fixation", "tfMRI_WM_0BK_BODY_zstat1.nii.gz", "hcp_wm", "Body image 0-back task  vs fixation", False),
    ("WM_0BK_FACE", "Face image 0-back task vs fixation", "tfMRI_WM_0BK_FACE_zstat1.nii.gz", "hcp_wm", "Face image 0-back task vs fixation", False),
    ("WM_0BK_PLACE", "Place image 0-back task vs fixation", "tfMRI_WM_0BK_PLACE_zstat1.nii.gz", "hcp_wm", "Place image 0-back task vs fixation", False),
    ("WM_0BK_TOOL", "Tool image 0-back task vs fixation", "tfMRI_WM_0BK_TOOL_zstat1.nii.gz", "hcp_wm", "Tool image 0-back task vs fixation", False),
    ("WM_0BK", "0-back task versus fixation", "tfMRI_WM_0BK_zstat1.nii.gz", None, None, False),
    ("WM_2BK_0BK", "2-back vs 0-back", "tfMRI_WM_2BK_minus_0BK_zstat1.nii.gz", "hcp_wm", "2-back vs 0-back", True),
    ("WM_2BK_BODY", "Body image 2-back task vs fixation", "tfMRI_WM_2BK_BODY_zstat1.nii.gz", "hcp_wm", "Body image 2-back task vs fixation", False),
    ("WM_2BK_FACE", "Face image 2-back task vs fixation", "tfMRI_WM_2BK_FACE_zstat1.nii.gz", "hcp_wm", "Face image 2-back task vs fixation", False),
    ("WM_2BK_PLACE", "Place image 2-back task vs fixation", "tfMRI_WM_2BK_PLACE_zstat1.nii.gz", "hcp_wm", "Place image 2-back task vs fixation", False),
    ("WM_2BK_TOOL", "Tool image 2-back task vs fixation", "tfMRI_WM_2BK_TOOL_zstat1.nii.gz", "hcp_wm", "Tool image 2-back task vs fixation", False),
    ("WM_2BK", "2-back task versus fixation", "tfMRI_WM_2BK_zstat1.nii.gz", None, None, False),
    ("WM_BODY_AVERAGE", "Body image versus face, place, tool image", "tfMRI_WM_BODY_minus_AVG_zstat1.nii.gz", "hcp_wm", "Body image versus face, place, tool image", False),
    ("WM_BODY", "Body image", "tfMRI_WM_BODY_zstat1.nii.gz", None, None, False),
    ("WM_FACE_AVERAGE", "Face image versus body, place, tool image", "tfMRI_WM_FACE_minus_AVG_zstat1.nii.gz", "hcp_wm", "Face image versus body, place, tool image", False),
    ("WM_FACE", "Face image", "tfMRI_WM_FACE_zstat1.nii.gz", None, None, False),
    ("WM_PLACE_AVERAGE", "Place image versus face, body, tool image", "tfMRI_WM_PLACE_minus_AVG_zstat1.nii.gz", "hcp_wm", "Place image versus face, body, tool image", False),
    ("WM_PLACE", "Place image", "tfMRI_WM_PLACE_zstat1.nii.gz", None, None, False),
    ("WM_TOOL_AVERAGE", "Tool image versus face, place, body image", "tfMRI_WM_TOOL_minus_AVG_zstat1.nii.gz", "hcp_wm", "Tool image versus face, place, body image", False),
    ("WM_TOOL", "Tool image", "tfMRI_WM_TOOL_zstat1.nii.gz", None, None, False),
]


def registry_entries(repo_root: Path) -> list[ContrastRegistryEntry]:
    """Build registry rows and check that referenced files and IBC labels exist.

    Args:
        repo_root (Path): Repository root.

    Returns:
        list[ContrastRegistryEntry]: Validated contrast rows.
    """
    hcp_index = json.loads((repo_root / "data/external/hcp/index.json").read_text())
    ibc_index = json.loads((repo_root / "data/external/ibc/index.json").read_text())
    hcp_by_name = {Path(row["path"]).name: row["path"] for row in hcp_index}
    ibc_pairs = {(row.get("task"), row.get("contrast_definition")) for row in ibc_index}
    entries: list[ContrastRegistryEntry] = []
    for contrast_id, query_text, filename, ibc_task, ibc_definition, paper_in_fig4 in REGISTRY_SPEC:
        if filename not in hcp_by_name:
            raise FileNotFoundError(f"HCP file {filename} is not in the HCP index")
        if ibc_task is not None and (ibc_task, ibc_definition) not in ibc_pairs:
            raise KeyError(f"IBC contrast not found: {ibc_task} / {ibc_definition}")
        entries.append(
            ContrastRegistryEntry(
                contrast_id=contrast_id,
                query_text=query_text,
                hcp_path=hcp_by_name[filename],
                ibc_task=ibc_task,
                ibc_contrast_definition=ibc_definition,
                paper_in_fig4=paper_in_fig4,
            )
        )
    return entries


def write_registry(repo_root: Path, output_path: Path) -> Path:
    """Write the registry JSON.

    Args:
        repo_root (Path): Repository root.
        output_path (Path): Destination JSON path.

    Returns:
        Path: The written file.
    """
    entries = registry_entries(repo_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [entry.model_dump() for entry in entries]
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {len(entries)} contrasts to {output_path}")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/external/benchmark/hcp_ibc_contrast_registry.json"),
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    write_registry(args.repo_root.resolve(), args.output)


if __name__ == "__main__":
    main()
