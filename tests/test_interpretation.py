import json

import pytest

from ai_buckingham import interpretation, workflow


@pytest.fixture
def selected_state():
    return {
        "prompt_problem": "Interpret the fitted response in two regimes.",
        "workflow_result": {"local_workflows": [
            {"scope_id": "regime_0", "status": "success", "locked_count": 1,
             "final_solution": {"input_formulas": ["u * h / nu"]}},
            {"scope_id": "regime_1", "status": "success", "locked_count": 2,
             "final_solution": {"input_formulas": ["y / h", "u * y / nu"]}},
            {"scope_id": "regime_2", "status": "failed"},
        ]},
        "interpretation_knowledge_retrieval": {"matches": [{
            "entry_id": "reynolds", "canonical_name": "Reynolds number",
            "defining_expression": "u * h / nu",
        }]},
    }


@pytest.fixture
def model_response():
    return {"scopes": [
        {"scope_id": "regime_1", "joint_explanation": "The groups describe two inputs.", "record_ids": [],
         "groups": [
             {"group_index": 2, "explanation": "Viscous wall distance.", "record_ids": []},
             {"group_index": 1, "explanation": "Relative wall distance.", "record_ids": []},
         ]},
        {"scope_id": "regime_0", "joint_explanation": None, "record_ids": [],
         "groups": [{"group_index": 1, "explanation": "A Reynolds number.", "record_ids": ["reynolds"]}]},
    ]}


class StubModel:
    def __init__(self, response):
        self.response = response

    def with_structured_output(self, schema, *, method):
        assert schema is interpretation.FinalInterpretation
        assert method == "function_calling"
        return self

    def invoke(self, messages):
        self.payload = json.loads(messages[1].content)
        return self.response


def test_interpretation_covers_selected_scopes_and_groups_in_result_order(selected_state, model_response):
    model_response["scopes"][1]["record_ids"] = ["reynolds"]
    model = StubModel(model_response)
    result = interpretation.generate_interpretation(selected_state, model=model)

    assert [scope["scope_id"] for scope in result["scopes"]] == ["regime_0", "regime_1"]
    assert [group["group_index"] for group in result["scopes"][1]["groups"]] == [1, 2]
    assert model.payload["selected_scopes"][1]["groups"][1]["formula"] == "u * y / nu"
    assert result["scopes"][0]["groups"][0]["record_ids"] == ["reynolds"]
    assert result["scopes"][0]["record_ids"] == []


@pytest.mark.parametrize("bad_output", ["missing scope", "duplicate group", "missing joint", "unknown record"])
def test_interpretation_rejects_unusable_model_output(selected_state, model_response, bad_output):
    scopes = model_response["scopes"]
    if bad_output == "missing scope":
        scopes.pop()
    elif bad_output == "duplicate group":
        scopes[0]["groups"][0]["group_index"] = 1
    elif bad_output == "missing joint":
        scopes[0]["joint_explanation"] = None
    else:
        scopes[0]["groups"][0]["record_ids"] = ["invented_record"]

    with pytest.raises(ValueError):
        interpretation.generate_interpretation(selected_state, model=StubModel(model_response))


def test_workflow_preserves_selected_results_when_interpretation_fails(monkeypatch, selected_state):
    state = selected_state
    retrieval = state.pop("interpretation_knowledge_retrieval")
    monkeypatch.setattr(workflow._presentation, "display_final_workflow_summary", lambda state: None)
    monkeypatch.setattr(workflow._knowledge, "safe_retrieve_dimensionless_interpretation_evidence",
                        lambda **kwargs: retrieval)

    def unavailable(_state):
        raise ValueError("Invalid model response")

    monkeypatch.setattr(interpretation, "generate_interpretation", unavailable)
    update = workflow.workflow_report_node(state)

    assert update["final_interpretation"] is None
    assert "physical_formulas" in update["final_report"]
    assert update["interpretation_knowledge_retrieval"] is retrieval
    assert "workflow_result" not in update
