#!/usr/bin/env python3
"""Summarize EFA struct layouts from objects built with DWARF."""

import argparse
import json
import re
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path


TARGETS = {
    "efa_data_path_direct_cq",
    "efa_ibv_cq",
    "efa_cq",
    "efa_cntr",
}

STAT_NAMES = {
    "size": "size",
    "cachelines": "cachelines",
    "members": "members",
    "holes": "holes",
    "sum holes": "hole_bytes",
    "padding": "tail_padding",
    "paddings": "embedded_paddings",
    "sum paddings": "embedded_padding_bytes",
    "forced alignments": "forced_alignments",
    "forced holes": "forced_holes",
    "sum forced holes": "forced_hole_bytes",
    "bit holes": "bit_holes",
    "sum bit holes": "hole_bits",
    "bit_padding": "tail_padding_bits",
}

# Indented definitions belong to embedded members. The closing brace of a
# top-level definition can be followed by attributes.
DEFINITION = re.compile(r"^struct (\w+) \{", re.MULTILINE)
END_DEFINITION = re.compile(r"^}[^\n]*", re.MULTILINE)
STAT_COMMENT = re.compile(r"^\t/\* (.*) \*/$", re.MULTILINE)


@dataclass
class Layout:
    name: str
    source: Path
    raw: str
    stats: dict

    @property
    def is_efa_struct(self):
        return self.name.startswith("efa_")

    @property
    def wasted(self):
        return (self.stats["hole_bytes"] - self.stats["forced_hole_bytes"]
                + self.stats["tail_padding"] + self.stats["embedded_padding_bytes"])


def parse_layouts(output, source):
    definitions = list(DEFINITION.finditer(output))
    for i, definition in enumerate(definitions):
        end = definitions[i + 1].start() if i + 1 < len(definitions) else len(output)
        name = definition.group(1)
        body = output[definition.start():end]
        close = END_DEFINITION.search(body)
        if close is None:
            raise ValueError(f"{source}: unterminated struct {name}")
        raw = body[:close.end()]
        stats = {}
        # pahole indents each level by one tab. Parse only this type's stats,
        # and match whole labels so "sum holes" or "forced holes" cannot
        # masquerade as the "holes" count.
        for comment in STAT_COMMENT.findall(raw):
            for field in comment.split(", "):
                label, _, value = field.partition(": ")
                if label in STAT_NAMES:
                    stats[STAT_NAMES[label]] = int(value.removesuffix(" bits"))
        if not {"size", "cachelines", "members"} <= stats.keys():
            raise ValueError(f"{source}: missing layout statistics for struct {name}")
        yield Layout(name, source, raw,
                     {key: stats.get(key, 0) for key in STAT_NAMES.values()})


def find_objects(path):
    # Libtool can build both static and PIC objects for one translation unit.
    # Prefer the static object when present and support shared-only builds too.
    return sorted(obj for obj in path.rglob("*.o") if obj.is_file()
                  and (obj.parent.name != ".libs"
                       or not (obj.parent.parent / obj.name).is_file()))


def scan_layouts(path, raw_output):
    objects = find_objects(path)
    if not objects:
        raise ValueError(f"No .o files found in {path}. Build with -g first.")
    print(f"Scanning {len(objects)} object files in {path}...")

    layouts = {}
    with raw_output.open("w", encoding="utf-8") if raw_output else nullcontext() as raw_file:
        for obj in objects:
            try:
                result = subprocess.run(
                    ["pahole", "-F", "dwarf", "-c", "64", str(obj)],
                    check=True, capture_output=True, text=True, timeout=30)
            except subprocess.CalledProcessError as error:
                # These two translation units are empty with HAVE_LTTNG=0.
                tracepoint = obj.name.rsplit("-", 1)[-1] in {
                    "efa_tp_def.o", "efa_proto_tracepoint_def.o"}
                no_dwarf = f"pahole: file '{obj}' has no dwarf type information."
                if tracepoint and not error.stdout.strip() and error.stderr.strip() == no_dwarf:
                    print(f"Skipping empty LTTng tracepoint object: {obj}")
                    continue
                raise ValueError(f"pahole failed for {obj} (exit {error.returncode}): "
                                 f"{error.stderr.strip()}") from error
            except subprocess.TimeoutExpired as error:
                raise ValueError(f"pahole timed out for {obj}") from error
            if raw_file:
                raw_file.write(f"/* {obj} */\n{result.stdout}\n")
            for layout in parse_layouts(result.stdout, obj):
                previous = layouts.setdefault(layout.name, layout)
                if layout.is_efa_struct and layout.stats != previous.stats:
                    differences = ", ".join(
                        f"{metric} {previous.stats[metric]} != {value}"
                        for metric, value in layout.stats.items()
                        if previous.stats[metric] != value)
                    raise ValueError(f"Conflicting layouts for {layout.name}: "
                                     f"{previous.source} and {layout.source} ({differences})")
    return list(layouts.values())


def print_heading(title):
    print(f"\n{'=' * 90}\n {title}\n{'=' * 90}")


def print_table(title, layouts, metric=None, limit=20):
    print_heading(title)
    print(f"  {'Struct':<45} {'Size':>6} {'Holes':>6} {'Hole B':>6} "
          f"{'Tail B':>6} {'Wasted':>7} {'CL':>4}")
    print(f"  {'-' * 45} {'-' * 6} {'-' * 6} {'-' * 6} "
          f"{'-' * 6} {'-' * 7} {'-' * 4}")
    if metric:
        layouts = sorted(layouts, key=metric, reverse=True)
        layouts = [layout for layout in layouts if metric(layout) > 0]
    for layout in layouts[:limit]:
        stats = layout.stats
        print(f"  {layout.name:<45} {stats['size']:>6} {stats['holes']:>6} "
              f"{stats['hole_bytes']:>6} {stats['tail_padding']:>6} "
              f"{layout.wasted:>7} {stats['cachelines']:>4}")


def print_summary(layouts, efa_layouts):
    print(f"\nTotal structs found: {len(layouts)}")
    print(f"EFA-specific structs: {len(efa_layouts)}")
    print(f"EFA structs with holes: {sum(s.stats['holes'] > 0 for s in efa_layouts)}")
    print(f"Total wasted bytes in EFA structs: {sum(s.wasted for s in efa_layouts)}")

    print_table("CQ and Counter Structs", [s for s in efa_layouts if s.name in TARGETS])
    print_table("Largest EFA Structs", efa_layouts, lambda s: s.stats["size"])
    print_table("Most Holes (EFA)", efa_layouts, lambda s: s.stats["holes"])
    print_table("Most Wasted Bytes (EFA)", efa_layouts, lambda s: s.wasted)
    print_table("Largest All Structs", layouts, lambda s: s.stats["size"], limit=25)
    print_table("Most Wasted Bytes (All)", layouts, lambda s: s.wasted, limit=25)
    print_heading("Hole Details (EFA structs with wasted bytes)")
    for layout in sorted(efa_layouts, key=lambda s: s.wasted, reverse=True)[:15]:
        if layout.wasted == 0:
            break
        print(f"\n  {layout.name} (size={layout.stats['size']}, "
              f"holes={layout.stats['holes']}, wasted={layout.wasted}B)")
        for line in layout.raw.splitlines():
            if ("XXX" in line and "hole" in line
                    or "padding" in line and "/*" in line and "sum" not in line):
                print(f"    {line.strip()}")


def read_baseline(path):
    contents = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(contents, dict) or not isinstance(contents.get("holes"), dict):
        raise ValueError(f"{path}: expected a 'holes' object")
    holes = contents["holes"]
    for name, count in holes.items():
        if not name.startswith("efa_") or type(count) is not int or count < 0:
            raise ValueError(f"{path}: invalid hole count for {name}: {count!r}")
    require_targets(holes, path)
    return holes


def require_targets(layouts, source):
    missing = TARGETS - layouts.keys()
    if missing:
        raise ValueError(f"{source}: missing required structs: {', '.join(sorted(missing))}")


def check_baseline(actual, baseline_path):
    baseline = read_baseline(baseline_path)
    if actual == baseline:
        print("No improvement but no hole increase")
        return

    errors = []
    for name in sorted(actual.keys() | baseline.keys()):
        allowed = baseline.get(name, 0)
        if name not in actual:
            print(f"Removed baseline struct: {name} ({allowed} holes)")
        elif name not in baseline:
            print(f"Added struct: {name} ({actual[name]} holes, allowed 0)")
        elif actual[name] < allowed:
            print(f"Improved {name}: {allowed} -> {actual[name]} holes")
        if name in actual and actual[name] > allowed:
            errors.append(f"{name}: {actual[name]} holes exceeds baseline of {allowed}")
    if errors:
        raise ValueError("\n".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object-dir", type=Path, default=Path(__file__).resolve().parent / "src",
                        help="directory containing the built EFA objects")
    parser.add_argument("--report-json", type=Path, help="write sorted struct layout statistics")
    parser.add_argument("--raw-output", type=Path, help="save complete per-object pahole output")
    parser.add_argument("--baseline", type=Path, help="enforce hole limits from the base branch")
    args = parser.parse_args()

    try:
        layouts = scan_layouts(args.object_dir, args.raw_output)
        efa_layouts = sorted((s for s in layouts if s.is_efa_struct), key=lambda s: s.name)
        report = {s.name: s.stats for s in efa_layouts}
        if not report:
            raise ValueError(f"{args.object_dir}: no EFA struct layouts found")
        require_targets(report, args.object_dir)
        print_summary(layouts, efa_layouts)
        if args.report_json:
            args.report_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                        encoding="utf-8")
        if args.baseline:
            check_baseline({name: stats["holes"] for name, stats in report.items()}, args.baseline)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
