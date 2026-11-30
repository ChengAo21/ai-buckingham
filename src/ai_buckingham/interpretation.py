"""Interpret selected relations with the evidence from the report stage."""
from __future__ import annotations

import json
from typing import Annotated

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import Field, StringConstraints

from . import models
from .schemas import StrictModel, model_dict


_Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class GroupInterpretation(StrictModel):
    group_index: int = Field(ge=1, strict=True)
    explanation: _Text
    record_ids: list[str]


class ScopeInterpretation(StrictModel):
    scope_id: _Text
    groups: list[GroupInterpretation]
    joint_explanation: _Text | None
    record_ids: list[str]


class FinalInterpretation(StrictModel):
    scopes: list[ScopeInterpretation]


def _selected_scopes(state: dict) -> list[dict]:
    scopes = []
    seen = set()
    for local in (state.get("workflow_result") or {}).get("local_workflows", []):
        if local.get("status") != "success":
            continue
        scope_id = local.get("scope_id")
        final = local.get("final_solution") or {}
        formulas = final.get("input_formulas") or []
        if (not scope_id or scope_id in seen or not formulas
                or len(formulas) != local.get("locked_count")):
            raise ValueError("Selected scopes and group formulas must be complete and distinct")
        seen.add(scope_id)
        scopes.append({
            "scope_id": scope_id,
            "similarity_type": local.get("similarity_type"),
            "output_formula": final.get("output_dimensionless_formula"),
            "groups": [
                {"group_index": index, "formula": formula}
                for index, formula in enumerate(formulas, start=1)
            ],
        })
    if not scopes:
        raise ValueError("No successful scope is available for interpretation")
    return scopes


def _validate_response(value, scopes: list[dict], evidence: list[dict]) -> dict:
    report = FinalInterpretation.model_validate(model_dict(value))
    allowed_ids = {item["entry_id"] for item in evidence}
    by_scope = {item.scope_id: item for item in report.scopes}
    if len(by_scope) != len(report.scopes) or set(by_scope) != {item["scope_id"] for item in scopes}:
        raise ValueError("Interpretation must cover every selected scope exactly once")

    ordered = []
    for selected in scopes:
        scope = by_scope[selected["scope_id"]]
        by_group = {group.group_index: group for group in scope.groups}
        expected = [group["group_index"] for group in selected["groups"]]
        if len(by_group) != len(scope.groups) or set(by_group) != set(expected):
            raise ValueError("Interpretation must cover every selected group exactly once")
        if (len(expected) > 1) != (scope.joint_explanation is not None):
            raise ValueError("Joint interpretation must describe scopes with multiple groups")
        ids = set(scope.record_ids)
        for group in scope.groups:
            ids.update(group.record_ids)
        if not ids <= allowed_ids:
            raise ValueError("Interpretation references an unknown retrieval record")
        data = scope.model_dump(mode="json")
        data["groups"] = [by_group[index].model_dump(mode="json") for index in expected]
        if len(expected) == 1:
            group = data["groups"][0]
            group["record_ids"] = list(dict.fromkeys(group["record_ids"] + data["record_ids"]))
            data["record_ids"] = []
        ordered.append(data)
    return {"scopes": ordered}


def generate_interpretation(state: dict, *, model=None) -> dict:
    """Produce a validated interpretation using only selected results and saved retrieval."""
    scopes = _selected_scopes(state)
    retrieval = state.get("interpretation_knowledge_retrieval") or {}
    evidence = [
        {key: item.get(key) for key in (
            "entry_id", "canonical_name", "defining_expression", "physical_interpretation",
        )}
        for item in retrieval.get("matches", [])
        if isinstance(item.get("entry_id"), str) and item["entry_id"]
    ]
    ledger = state.get("dimension_ledger") or {}
    result = state.get("workflow_result") or {}
    payload = {
        "problem": state.get("prompt_problem", ""),
        "physical_quantities": [
            {key: item.get(key) for key in ("csv_name", "quantity_name", "physical_definition")}
            for item in ledger.get("variables", [])
        ],
        "output_variable": state.get("output_var"),
        "input_preprocessing": result.get("dimensionless_input_preprocessing") or {},
        "selected_scopes": scopes,
        "retrieved_relations": evidence,
    }
    hp = state.get("manual_hyperparams") or {}
    word_limit = max(30, int(hp.get("workflow_report_max_words", 70)))
    client = models._require_model_ready(
        models.interpretation_llm if model is None else model, "interpretation",
    )
    generator = client.with_structured_output(FinalInterpretation, method="function_calling")
    value = generator.invoke([
        SystemMessage(content=(
            "Briefly interpret the final dimensionless relations supplied as data. "
            "Use each selected scope ID exactly once and explain every selected group by its supplied index. "
            "The groups are learned input coordinates. The output_formula separately defines the response "
            "coordinate. No formula for the response as a function of those inputs is supplied. "
            "Describe the constituents and physical meaning of each input group without implying an equality, "
            "proportionality, or trend for the response. Do not call any group a velocity or other dimensional "
            "scale. If a scope has multiple groups, say that they are used together as input coordinates "
            "for a single response. They are never alternatives or separate predictions. "
            "For a single-group scope, set joint_explanation to null and the scope's record_ids to []. "
            "For each explanation, copy relevant entry_id values exactly into record_ids, "
            "using [] when none apply. Use retrieved relations as context for the physical quantities. "
            "Name a standard group only when its defining form is evident in the supplied group. "
            "Do not write new equations or use rounded exponents to assert exact equivalence. "
            "Avoid causal claims, universal laws, and assertions about what the fit predicts or validates. "
            "Do not infer regime boundaries, fitted powers, or additional results from the supplied selection. "
            "Use short affirmative statements. The report already prints the formulas and group labels. "
            f"Aim for at most {word_limit} words of plain English per scope. "
            "Keep numerical results and formulas separate from the interpretation."
        )),
        HumanMessage(content=json.dumps(payload, ensure_ascii=False, allow_nan=False)),
    ])
    return _validate_response(value, scopes, evidence)
