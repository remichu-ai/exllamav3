#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def _sorted_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    return torch.equal(
        left.reshape(-1).sort().values,
        right.reshape(-1).sort().values,
    )


def verify_record(record: dict) -> dict:
    candidate_indices = record["candidate_indices"].long()
    reference_indices = record["reference_indices"].long()
    candidate_values = record["candidate_values"].float()
    reference_values = record["reference_values"].float()
    width = int(record["score_width"])
    k = int(record["k"])

    in_bounds = bool(record.get("candidate_in_bounds", True)) and bool(
        ((candidate_indices >= 0) & (candidate_indices < width)).all().item()
    )
    unique = int(torch.unique(candidate_indices).numel()) == k
    index_set_match = _sorted_equal(candidate_indices, reference_indices)
    value_multiset_match = _sorted_equal(candidate_values, reference_values)
    reference_threshold = float(reference_values.amin().item())
    candidate_below_threshold = int(
        (candidate_values < reference_threshold).sum().item()
    )
    live_length_match = (
        record.get("live_length_device") is None
        or int(record["live_length_device"]) == int(record["live_length_host"])
    )

    full_score_reference_match = None
    full_score_value_match = None
    boundary_tie_equivalent = False
    full_score_boundary_tie_equivalent = False
    full_scores = record.get("full_scores")
    if full_scores is not None:
        recomputed_values, recomputed_indices = full_scores.float().topk(
            k, dim=-1, sorted=True
        )
        full_score_reference_match = _sorted_equal(
            recomputed_indices, reference_indices
        )
        full_score_value_match = _sorted_equal(
            recomputed_values, reference_values
        )
        if not full_score_reference_match and full_score_value_match:
            reference_only = sorted(
                set(reference_indices.reshape(-1).tolist())
                - set(recomputed_indices.reshape(-1).tolist())
            )
            recomputed_only = sorted(
                set(recomputed_indices.reshape(-1).tolist())
                - set(reference_indices.reshape(-1).tolist())
            )
            differing_reference = reference_only + recomputed_only
            full_score_boundary_tie_equivalent = bool(differing_reference) and all(
                float(full_scores.reshape(-1)[index].item()) == reference_threshold
                for index in differing_reference
            )
        if not index_set_match and value_multiset_match and candidate_below_threshold == 0:
            candidate_only = sorted(
                set(candidate_indices.reshape(-1).tolist())
                - set(reference_indices.reshape(-1).tolist())
            )
            reference_only = sorted(
                set(reference_indices.reshape(-1).tolist())
                - set(candidate_indices.reshape(-1).tolist())
            )
            differing = candidate_only + reference_only
            boundary_tie_equivalent = bool(differing) and all(
                float(full_scores.reshape(-1)[index].item()) == reference_threshold
                for index in differing
            )

    passed = all(
        (
            in_bounds,
            unique,
            index_set_match,
            value_multiset_match,
            candidate_below_threshold == 0,
            live_length_match,
            full_score_reference_match is not False
            or full_score_boundary_tie_equivalent,
            full_score_value_match is not False,
        )
    )
    return {
        "passed": passed,
        "token_position": int(record["token_position"]),
        "layer": int(record["layer"]),
        "in_bounds": in_bounds,
        "unique": unique,
        "index_set_match": index_set_match,
        "value_multiset_match": value_multiset_match,
        "candidate_below_threshold": candidate_below_threshold,
        "reference_threshold": reference_threshold,
        "live_length_match": live_length_match,
        "full_score_reference_match": full_score_reference_match,
        "full_score_value_match": full_score_value_match,
        "boundary_tie_equivalent": boundary_tie_equivalent,
        "full_score_boundary_tie_equivalent": full_score_boundary_tie_equivalent,
    }


def verify_trace(
    root: Path,
    expected_layers: int | None = 21,
    require_full_scores: bool = True,
) -> dict:
    paths = sorted(root.glob("token_*_layer_*.pt"))
    results = []
    layers_by_token: dict[int, set[int]] = {}
    for path in paths:
        record = torch.load(path, map_location="cpu", weights_only=False)
        result = verify_record(record)
        result["path"] = str(path)
        results.append(result)
        layers_by_token.setdefault(result["token_position"], set()).add(result["layer"])

    layer_coverage = {}
    coverage_pass = bool(layers_by_token)
    for token, layers in sorted(layers_by_token.items()):
        count_match = expected_layers is None or len(layers) == expected_layers
        layer_coverage[str(token)] = {
            "count": len(layers),
            "layers": sorted(layers),
            "expected_count_match": count_match,
        }
        coverage_pass = coverage_pass and count_match

    failed = [result for result in results if not result["passed"]]
    full_score_records = sum(
        result["full_score_reference_match"] is not None for result in results
    )
    full_score_coverage_pass = not require_full_scores or full_score_records == len(results)
    summary = {
        "passed": (
            bool(results)
            and not failed
            and coverage_pass
            and full_score_coverage_pass
        ),
        "root": str(root),
        "records": len(results),
        "tokens": len(layers_by_token),
        "expected_layers": expected_layers,
        "coverage_pass": coverage_pass,
        "full_score_coverage_pass": full_score_coverage_pass,
        "layer_coverage": layer_coverage,
        "failed_records": len(failed),
        "boundary_tie_failures": sum(
            result["boundary_tie_equivalent"] for result in failed
        ),
        "offline_boundary_tie_records": sum(
            result["full_score_boundary_tie_equivalent"] for result in results
        ),
        "failures": failed,
        "full_score_records": full_score_records,
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offline verifier for GLM per-token indexer top-k oracle dumps"
    )
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument(
        "--expected-layers",
        type=int,
        default=21,
        help="required number of full-indexer layers per token (default: 21)",
    )
    parser.add_argument("--json", type=Path, help="optional JSON summary path")
    parser.add_argument(
        "--allow-online-reference-only",
        action="store_true",
        help=(
            "allow records without full score rows; these retain per-token online "
            "torch.topk evidence but cannot be independently recomputed offline"
        ),
    )
    args = parser.parse_args()

    summary = verify_trace(
        args.trace_dir,
        args.expected_layers,
        require_full_scores=not args.allow_online_reference_only,
    )
    for failure in summary["failures"][:20]:
        print(
            "FAIL "
            f"token={failure['token_position']} layer={failure['layer']} "
            f"set={failure['index_set_match']} values={failure['value_multiset_match']} "
            f"below_threshold={failure['candidate_below_threshold']} "
            f"bounds={failure['in_bounds']} unique={failure['unique']} "
            f"live_length={failure['live_length_match']} "
            f"boundary_tie={failure['boundary_tie_equivalent']}"
        )
    if not summary["coverage_pass"]:
        for token, coverage in summary["layer_coverage"].items():
            if not coverage["expected_count_match"]:
                print(
                    f"FAIL token={token} layer_coverage={coverage['count']}/"
                    f"{summary['expected_layers']} layers={coverage['layers']}"
                )
    if not summary["full_score_coverage_pass"]:
        print(
            f"FAIL full_score_coverage={summary['full_score_records']}/"
            f"{summary['records']} (strict offline recompute requires every record)"
        )
    print(
        f"{'PASS' if summary['passed'] else 'FAIL'} records={summary['records']} "
        f"tokens={summary['tokens']} failed_records={summary['failed_records']} "
        f"boundary_tie_failures={summary['boundary_tie_failures']} "
        f"offline_boundary_ties={summary['offline_boundary_tie_records']} "
        f"coverage={summary['coverage_pass']} "
        f"full_score_records={summary['full_score_records']} "
        f"full_score_coverage={summary['full_score_coverage_pass']}"
    )
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
