"""Load the reference instruction and audit the actual Codex inputs."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from urllib.request import ProxyHandler, build_opener


def reference_instruction(catalog, task):
    entry = json.loads(Path(catalog).read_text(encoding="utf-8"))[task]
    instruction = entry["short"] + "\n\n" + entry["detailed"]
    if (instruction != entry["instruction"]
            or hashlib.sha256(instruction.encode()).hexdigest() != entry["sha256"]):
        raise ValueError(f"Reference instruction checksum mismatch for {task}")
    return instruction


def verify(session):
    url = os.environ["TWIN_RUA_ENV_URL"]
    with build_opener(ProxyHandler({})).open(url + "/info", timeout=8) as response:
        info = json.load(response)
    expected = os.environ["TWIN_RUA_INSTRUCTION_SHA256"]
    meta = info["metadata"]
    if (meta.get("instruction_sha256") != expected
            or meta.get("layout_sha256") != os.environ["TWIN_LAYOUT_SHA256"]
            or meta.get("seed") != int(os.environ["TWIN_SEED"])):
        raise RuntimeError("Native allocation identity or instruction hash differs from the ledger")
    return verify_record(Path(session), info, expected,
                         twin=os.environ.get("TWIN_RUA_TWIN_AUDIT") == "1")


def verify_record(folder, info, expected_sha256, *, twin=False):
    task = info["task"]
    short = info["metadata"]["instruction"]
    user = (folder / "codex_user_input.md").read_text(encoding="utf-8")
    effective = (folder / "effective_prompt.md").read_text(encoding="utf-8")
    system = (folder / "codex_base_instructions.md").read_text(encoding="utf-8")
    tools = json.loads((folder / "tools.json").read_text())
    names = {tool["name"] for tool in tools}

    prefix = f"Task: {task}\nInstruction: "
    task_text, separator, state_text = user.removeprefix(prefix).partition(
        "\n\nInitial measured environment state: ")
    instruction_digest = hashlib.sha256(task_text.encode()).hexdigest()
    matched = (user.startswith(prefix) and task_text.startswith(short + "\n\n")
               and instruction_digest == expected_sha256)
    structured = re.fullmatch(
        r'(\{[^\n]*\})\n\nRobot reference resources \(read-only exact paths; use native file tools when needed\):\n(\[[^\n]*\])',
        state_text,
    ) if separator else None
    state_meta = json.loads(structured[1]).get("metadata") if structured else None
    pure_state = state_meta == {"instruction": short}
    _, descriptor_marker, descriptor = system.partition("Environment description:\n")
    environment = json.JSONDecoder().raw_decode(descriptor)[0] if descriptor_marker else None
    native_environment = info["environment"]
    public_environment = {key: native_environment[key] for key in native_environment if key != "max_episode_steps"}
    native_description = environment == public_environment

    denied = ("Additional task requirements", "These clarify the task instruction",
              "instruction_supplements.json", "task_requirements.json", "remaining_steps",
              "remaining_native_steps", "max_episode_steps", "step_lim", "Native remaining control steps")
    skill_tools = names & {"list_skills", "read_skill", "write_skill"}
    skill_tools_ok = skill_tools == ({"list_skills", "read_skill"} if twin else set())
    twin_query_ok = ("twin_query" in names) == twin
    effective_ok = effective == system.rstrip() + "\n\n" + user.lstrip()
    no_denied_text = not any(text in effective for text in denied)
    passed = (matched and bool(structured) and pure_state and native_description and skill_tools_ok
              and twin_query_ok and effective_ok and no_denied_text)
    proof = {"passed": passed, "task": task, "official_instruction": task_text,
             "sha256_instruction": instruction_digest, "user_matches_official": matched,
             "user_structure": bool(structured), "public_state_instruction_verified": pure_state,
             "environment_descriptor_verified": native_description, "skill_tools": sorted(skill_tools),
             "twin_query_verified": twin_query_ok, "effective_prompt_verified": effective_ok,
             "no_denied_text": no_denied_text,
             "effective_sha256": hashlib.sha256(effective.encode()).hexdigest()}
    (folder / "prompt_audit.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2))
    if not passed:
        raise RuntimeError("Official prompt audit failed before SDK startup")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("task")
    args = parser.parse_args()
    print(reference_instruction(args.catalog, args.task), end="")


if __name__ == "__main__":
    main()
