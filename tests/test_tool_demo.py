import pytest

from scripts.tool_demo import get_device_specs, run_tool


def test_known_device_returns_specs():
    specs = get_device_specs("CAL-200")
    assert specs["device_id"] == "CAL-200"
    assert specs["accuracy_tolerance"] == "±0.025% of full scale"


def test_device_id_is_normalised():
    assert get_device_specs("  cal-200 ")["device_id"] == "CAL-200"


@pytest.mark.parametrize("bad_id", ["", "   ", None, 42])
def test_invalid_device_id_raises(bad_id):
    with pytest.raises(ValueError):
        get_device_specs(bad_id)


def test_unknown_device_lists_known_ids():
    with pytest.raises(ValueError, match="Known devices"):
        get_device_specs("XYZ-999")


def test_run_tool_success():
    content, is_error = run_tool("get_device_specs", {"device_id": "PRS-310"})
    assert not is_error
    assert "PRS-310" in content


def test_run_tool_unknown_device_is_error_not_crash():
    content, is_error = run_tool("get_device_specs", {"device_id": "XYZ-999"})
    assert is_error
    assert content.startswith("Error:")


def test_run_tool_rejects_unregistered_tool():
    content, is_error = run_tool("delete_device", {"device_id": "CAL-200"})
    assert is_error
    assert "unknown tool" in content


def test_run_tool_rejects_unexpected_arguments():
    content, is_error = run_tool("get_device_specs", {"device_id": "CAL-200", "force": True})
    assert is_error
